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

"""The profiler a scheduler process runs on request (``ProfileReq``).

The Rust engine host's forward thread drives it (``engine/rust_host.py``):
the control plane's profile requests and the note of each committed forward
(``note_forward``) reach it in the control plane's order, so ``start_step``
and ``num_steps`` count forwards, and the attention-TP peers rendezvous over
a CPU group around each trace they write.

Profilers: torch (CPU, GPU), CUDA_PROFILER, MEM snapshots, EXPERT_LOAD
counters, viztracer and Proton. Proton must be driven from the scheduler
process, not the frontend: its GPU hooks are per process, and the process
is torn down with SIGKILL, so an atexit-based finalize would never write the
profile.

A torch profile also records the host's spans (``ts_scheduler::profile``):
the event loop's phases and the C++ scheduler's on the control thread, and
the forward thread's operations, which run no torch op the profiler could
see. They are merged into the exported trace, on their threads' lanes, the
C++ scheduler's under the ``scheduler`` category and the rest under
``host``.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path

import torch
from tokenspeed_kernel.profiling import (
    ProfilingState,
    profile_config_from_env,
    proton_available,
    start_profiling,
    stop_profiling,
)

from tokenspeed.runtime.engine.io_struct import (
    ProfileReq,
    ProfileReqOutput,
    ProfileReqType,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.moe.expert_location import (
    EXPERT_LOAD_RECORD_SUFFIX,
    expert_load_recording_enabled,
)
from tokenspeed.runtime.utils.env import envs

logger = logging.getLogger(__name__)


def _profile_rank_tag(attn_mapping) -> str:
    """File-name tag identifying this scheduler process's profile outputs."""
    parts = []
    if attn_mapping.has_dp:
        parts.append(f"DP{attn_mapping.dp_rank}")
    parts.append(f"TP{attn_mapping.tp_rank}")
    return "-".join(parts)


# Kineto writes the trace's base time right before its event array.
_TRACE_HEAD = re.compile(rb'"baseTimeNanoseconds":\s*(\d+),\s*"traceEvents":\s*\[\s*')
# Bytes searched for that head: the device and distributed metadata before it.
_TRACE_HEAD_BYTES = 1 << 20
# Host span thread ids from here up are lane rows, not threads
# (ts_scheduler::profile::LANE_TID_BASE).
_LANE_TID_BASE = 1 << 40


def _export_with_host_spans(
    torch_profiler,
    path: str,
    spans: list[tuple[str, str, int, int, int]],
    threads: list[tuple[int, str]],
    pid: int,
) -> None:
    """Export ``torch_profiler``'s trace to ``path`` (gzipped JSON) with the
    host's ``spans`` on it.

    Kineto stamps CPU events with Unix time, as the host spans are, and
    writes each ``ts`` in microseconds after the trace's
    ``baseTimeNanoseconds``. The host's events go at the head of the event
    array while the trace streams into its gzip file, so a large trace is
    never held in memory. Torch exports a trace only once, so a trace the
    merge fails on is written as torch exported it, without the host spans:
    the failure must not fail the forward thread, which would end serving.

    Args:
        torch_profiler: A stopped ``torch.profiler.profile``.
        path: The trace file to write.
        spans: ``(name, category, tid, begin_ns, end_ns)`` per span, with
            times in nanoseconds of Unix time.
        threads: ``(tid, name)`` per thread that recorded spans.
        pid: This process's id, the pid of the trace's CPU events.
    """
    with tempfile.TemporaryDirectory(dir=os.path.dirname(path)) as scratch:
        raw = os.path.join(scratch, "trace.json")
        torch_profiler.export_chrome_trace(raw)
        try:
            _merge_host_spans(raw, path, spans, threads, pid)
        except Exception:
            logger.exception(
                "Could not merge the host spans; writing the torch trace "
                "without them"
            )
            with open(raw, "rb") as source, gzip.open(path, "wb") as sink:
                shutil.copyfileobj(source, sink)


def _merge_host_spans(
    raw: str,
    path: str,
    spans: list[tuple[str, str, int, int, int]],
    threads: list[tuple[int, str]],
    pid: int,
) -> None:
    """Write the torch trace ``raw`` (JSON) to ``path`` (gzipped JSON) with
    the host's spans; see ``_export_with_host_spans``."""
    with open(raw, "rb") as source:
        head = source.read(_TRACE_HEAD_BYTES)
        match = _TRACE_HEAD.search(head)
        if match is None:
            raise ValueError(
                "the torch trace has no baseTimeNanoseconds right before "
                "its traceEvents"
            )
        base_ns = int(match.group(1))
        events = [
            {
                "ph": "X",
                "cat": category,
                "name": name,
                "pid": pid,
                "tid": tid,
                "ts": (begin_ns - base_ns) / 1000,
                "dur": (end_ns - begin_ns) / 1000,
            }
            for name, category, tid, begin_ns, end_ns in spans
        ]
        # Named as torch names the threads it saw (by the kernel's thread
        # name); the control thread runs no torch op, so only this names
        # its lane. A lane row (ts_scheduler::profile::Lanes), no thread,
        # goes by its name alone.
        recorded = {tid for _, _, tid, _, _ in spans}
        events += [
            {
                "ph": "M",
                "name": "thread_name",
                "pid": pid,
                "tid": tid,
                "args": {
                    "name": (
                        thread if tid >= _LANE_TID_BASE else f"thread {tid} ({thread})"
                    )
                },
            }
            for tid, thread in threads
            if tid in recorded
        ]
        # What follows the array's opening: an event, or its end.
        rest = (head[match.end() :] + source.read(64)).lstrip()
        with gzip.open(path, "wb") as sink:
            sink.write(head[: match.end()])
            sink.write(b",".join(json.dumps(event).encode() for event in events))
            if events and not rest.startswith(b"]"):
                sink.write(b",")
            sink.write(rest)
            shutil.copyfileobj(source, sink)


def _is_npu_runtime() -> bool:
    try:
        from tokenspeed_kernel.platform import current_platform

        return bool(current_platform().is_npu)
    except Exception:
        npu_mod = getattr(torch, "npu", None)
        return bool(npu_mod is not None and npu_mod.is_available())


def _npu_profiler_config(
    *,
    output_dir: str,
    worker_name: str,
    activities: list[str],
    with_stack: bool | None,
    record_shapes: bool | None,
):
    import torch_npu.profiler as npu_prof

    act_map = {
        "CPU": npu_prof.ProfilerActivity.CPU,
        "GPU": npu_prof.ProfilerActivity.NPU,
        "NPU": npu_prof.ProfilerActivity.NPU,
    }
    npu_activities = []
    for name in activities:
        act = act_map.get(name)
        if act is not None and act not in npu_activities:
            npu_activities.append(act)
    if not npu_activities:
        return None

    level_name = os.environ.get("TOKENSPEED_NPU_PROFILER_LEVEL", "Level1")
    level = getattr(npu_prof.ProfilerLevel, level_name, npu_prof.ProfilerLevel.Level1)
    metrics_name = os.environ.get("TOKENSPEED_NPU_AIC_METRICS", "AiCoreNone")
    aic_metrics = getattr(
        npu_prof.AiCMetrics, metrics_name, npu_prof.AiCMetrics.AiCoreNone
    )
    exp_cfg = npu_prof._ExperimentalConfig(
        profiler_level=level,
        aic_metrics=aic_metrics,
    )
    # Never run NpuProfiler.analyse() synchronously inside /stop_profile:
    # parsing blocks the serving forward thread for seconds to minutes.
    handler = npu_prof.tensorboard_trace_handler(
        output_dir,
        worker_name=worker_name,
        analyse_flag=False,
    )
    return npu_prof.profile(
        activities=npu_activities,
        with_stack=with_stack if with_stack is not None else False,
        record_shapes=record_shapes if record_shapes is not None else False,
        on_trace_ready=handler,
        experimental_config=exp_cfg,
    )


def _spawn_npu_async_analyse(raw_dir: str) -> threading.Thread:
    def _worker() -> None:
        try:
            import torch_npu.profiler as npu_prof

            npu_prof.profiler.analyse(raw_dir)
        except Exception:
            logger.exception("Async NPU profiler analyse failed for %s", raw_dir)

    thread = threading.Thread(
        target=_worker,
        name=f"tokenspeed-npu-analyse-{os.path.basename(raw_dir)}",
        daemon=True,
    )
    thread.start()
    return thread


def _all_thread_profile_config():
    # The process-global flag also covers workers created before profiling.
    if not isinstance(
        getattr(torch.autograd.profiler, "_is_profiler_enabled", None), bool
    ):
        raise RuntimeError("missing process-global profiler state")
    try:
        return torch.profiler._ExperimentalConfig(profile_all_threads=True)
    except (AttributeError, TypeError) as exc:
        raise RuntimeError(str(exc)) from exc


class Profiler:
    """Profiling state and its start/stop, for one scheduler process.

    Args:
        server_args: The server arguments (``enable_eplb`` gates
            ``EXPERT_LOAD``).
        device: The device handle (expert-load counters), or None.
        attn_mapping: The attention mapping, for the trace file names.
        sync_size: Ranks that rendezvous around a trace: attention TP, or
            the world with pipeline parallelism.
        sync_group: Their CPU group (unused with one rank).
        host_spans: The host's span recording (ts-host's ``HostSpans``),
            which runs with a torch profile and is merged into its trace;
            None from a host binary that has none.
    """

    def __init__(
        self,
        *,
        server_args,
        device,
        attn_mapping,
        sync_size: int,
        sync_group,
        host_spans,
    ) -> None:
        self.server_args = server_args
        self._device = device
        self._host_spans = host_spans
        self.forward_ct = 0
        self.attn_tp_size = sync_size
        self.attn_tp_cpu_group = sync_group
        self.profile_rank_tag = _profile_rank_tag(attn_mapping)
        # Rendezvous buffer for _profile_sync, allocated once -- see
        # _profile_sync.
        self._profile_sync_buf = torch.zeros(1, dtype=torch.int32, device="cpu")
        # Tracks active utilization window state and completed window count.
        self._timeline_window_started = False
        self._timeline_window_count = 0
        self._startup_utilization_backend = self._read_configured_utilization_backend()
        self._npu_analyse_threads: list[threading.Thread] = []
        self.init_profiler()

    def note_forward(self, forward_mode: ForwardMode) -> None:
        """Count one committed forward and start or stop the profiler at the
        step a request asked for."""
        self.forward_ct += 1
        self._profile_batch_predicate(forward_mode)

    def init_profiler(self):
        self.torch_profiler = None
        self.profiler_output_dir: str | None = None
        self.profiler_activities: list[str] | None = None
        self.profile_id: str | None = None
        self.profiler_start_forward_ct: int | None = None
        self.profiler_target_forward_ct: int | None = None
        self.profiler_target_prefill_ct: int | None = None
        self.profiler_target_decode_ct: int | None = None
        self.profiler_prefill_ct: int | None = None
        self.profiler_decode_ct: int | None = None
        self.profile_by_stage: bool = False
        self.profile_in_progress: bool = False
        self.viztracer = None
        self._active_utilization_backend: str | None = None
        self._active_utilization_window: bool = False
        self._window_state_bound: bool = False
        self.npu_profiler = None
        self._npu_raw_dir: str | None = None

    def _read_configured_utilization_backend(self) -> str | None:
        cfg_path = os.environ.get("TOKENSPEED_TIMELINE_CONFIG")
        if not cfg_path:
            return None
        if self._device is not None:
            backend = self._device.utilization_backend()
            if backend is not None:
                return backend
        try:
            data = json.loads(Path(cfg_path).read_text())
        except (OSError, ValueError):
            return None
        if isinstance(data, dict):
            backend = data.get("backend")
            if isinstance(backend, str):
                from tokenspeed_kernel.timeline_backend import get_timeline_backend

                if get_timeline_backend(backend) is not None:
                    return backend
        return None

    def _configured_utilization_backend(self) -> str | None:
        startup = getattr(self, "_startup_utilization_backend", None)
        if startup is not None:
            return startup
        return self._read_configured_utilization_backend()

    def _timeline_start_error(self, *, profile_by_stage: bool) -> str | None:
        if not os.environ.get("TOKENSPEED_TIMELINE_CONFIG"):
            return None
        if profile_by_stage:
            return (
                "Utilization timelines do not support profile_by_stage; "
                "use explicit start_step/num_steps or /stop_profile windows."
            )
        if self._timeline_window_started:
            return (
                "A utilization timeline window is already active; "
                "call /stop_profile before starting another window."
            )
        return None

    def _validate_init_profile(
        self,
        *,
        activities: list[str],
        profile_by_stage: bool,
    ) -> str | None:
        timeline_error = self._timeline_start_error(profile_by_stage=profile_by_stage)
        if timeline_error is not None:
            return timeline_error
        if self.profile_in_progress:
            return "Profiling is already in progress. Call /stop_profile first."

        # All validation must precede any state mutation: the event loop runs
        # _profile_batch_predicate on every batch, so a rejected request that
        # left partial profiler state behind would crash the scheduler.
        is_npu = _is_npu_runtime()
        if is_npu:
            unsupported = sorted({"MEM", "CUDA_PROFILER", "PROTON"} & set(activities))
            if unsupported:
                return (
                    f"{', '.join(unsupported)} profiling is not supported on Ascend NPU."
                )
        if os.environ.get("TOKENSPEED_TIMELINE_CONFIG") and not activities:
            return "Utilization timelines require at least one profiling activity."
        if self._configured_utilization_backend() == "torch" and not (
            "CPU" in activities and "GPU" in activities
        ):
            return (
                "Torch utilization timelines require both CPU and GPU "
                "torch.profiler activities."
            )
        gpu_activities = sorted({"GPU", "PROTON"} & set(activities))
        if (
            gpu_activities
            and torch.version.hip
            and os.environ.get("HSA_TOOLS_DISABLE_REGISTER") == "1"
        ):
            # set_rocm_tool_registration_default turns registration off.
            return (
                f"{', '.join(gpu_activities)} profiling records no "
                "kernels on ROCm without profiler-tool registration; launch "
                "the server with HSA_TOOLS_DISABLE_REGISTER=0 to profile the GPU."
            )
        if "PROTON" in activities:
            conflicting = sorted({"GPU", "CUDA_PROFILER"} & set(activities))
            if conflicting:
                return (
                    "PROTON cannot be combined with "
                    f"{', '.join(conflicting)}: CUPTI/roctracer supports only "
                    "one GPU profiling client per process."
                )
            if not proton_available():
                return (
                    "Proton is not available: the installed "
                    "tokenspeed-triton does not provide a profiler."
                )
            if torch.version.hip and "HIP_VISIBLE_DEVICES" in os.environ:
                return (
                    "Proton on AMD requires ROCR_VISIBLE_DEVICES; "
                    "unset HIP_VISIBLE_DEVICES before calling /start_profile."
                )
            if ProfilingState.get().active:
                return (
                    "A Proton session is already active in this "
                    "process (e.g. via TOKENSPEED_KERNEL_PROFILE); it cannot "
                    "be controlled through /start_profile."
                )
        if "EXPERT_LOAD" in activities:
            if self._device is None:
                return "EXPERT_LOAD needs the device handle."
            if self.server_args.enable_eplb:
                # The rebalance owns the counters: its snapshot zeroes them,
                # so a profile window would be cut at every snapshot.
                return (
                    "EXPERT_LOAD cannot run under --enable-eplb: the "
                    "online rebalance snapshots and resets the same load "
                    "counters (its log reports the balancedness it saw)."
                )
            if not expert_load_recording_enabled():
                return (
                    "EXPERT_LOAD needs the routing load counters; start "
                    "the server with --expert-distribution-recorder-mode stat."
                )

        if not is_npu and ({"CPU", "GPU"} & set(activities)):
            try:
                _all_thread_profile_config()
            except RuntimeError as exc:
                return (
                    "This PyTorch runtime cannot provide all-thread phase "
                    f"profiling: {exc}"
                )
        return None

    def init_profile(
        self,
        output_dir: str | None,
        start_step: int | None,
        num_steps: int | None,
        activities: list[str] | None,
        with_stack: bool | None,
        record_shapes: bool | None,
        profile_by_stage: bool,
        profile_id: str,
    ) -> ProfileReqOutput:
        if output_dir is None:
            output_dir = envs.TOKENSPEED_PROFILER_DIR.get()
        if activities is None:
            activities = ["CPU", "NPU"] if _is_npu_runtime() else ["CPU", "GPU"]

        validation_error = self._validate_init_profile(
            activities=activities,
            profile_by_stage=profile_by_stage,
        )
        if "PROTON" in activities:
            if validation_error is not None:
                logger.warning(
                    f"Rejecting Proton profiling request on "
                    f"{self.profile_rank_tag}: {validation_error}"
                )
            # Share validation across attention TP peers before committing
            # profile state or scheduling a start, so a per-rank rejection
            # (e.g. an active TOKENSPEED_KERNEL_PROFILE session) cannot leave
            # peers blocked in start_profile's collective.
            any_validation_error = self._profile_sync(
                local_error=validation_error is not None
            )
            if any_validation_error:
                return ProfileReqOutput(
                    success=False,
                    message=(
                        validation_error
                        if validation_error is not None
                        else (
                            "A peer rank rejected the Proton profiling request; "
                            "check the peer ranks' logs for details."
                        )
                    ),
                )
        elif validation_error is not None:
            return ProfileReqOutput(success=False, message=validation_error)

        self.profile_by_stage = profile_by_stage
        self.profiler_output_dir = output_dir
        self.torch_profiler_with_stack = with_stack
        self.torch_profiler_record_shapes = record_shapes
        self.profiler_activities = activities
        self.profile_id = profile_id

        if start_step:
            self.profiler_start_forward_ct = max(start_step, self.forward_ct + 1)

        if num_steps:
            if self.profile_by_stage:
                self.profiler_target_prefill_ct = num_steps
                self.profiler_target_decode_ct = num_steps
                self.profiler_prefill_ct = 0
                self.profiler_decode_ct = 0
            elif start_step:
                self.profiler_target_forward_ct = (
                    self.profiler_start_forward_ct + num_steps
                )
            else:
                self.profiler_target_forward_ct = self.forward_ct + num_steps
            # The caller will be notified when reaching profiler_target_forward_ct
        else:
            self.profiler_target_forward_ct = None

        return ProfileReqOutput(success=True, message="Succeeded")

    def start_profile(
        self, stage: ForwardMode | None = None
    ) -> ProfileReqOutput | None:
        timeline_error = self._timeline_start_error(
            profile_by_stage=self.profile_by_stage or stage is not None
        )
        if timeline_error is not None:
            return ProfileReqOutput(success=False, message=timeline_error)

        activities = self.profiler_activities
        utilization_backend = self._configured_utilization_backend()
        timeline_window_active = bool(os.environ.get("TOKENSPEED_TIMELINE_CONFIG"))
        if utilization_backend == "torch" and (
            activities is None or not ("CPU" in activities and "GPU" in activities)
        ):
            self.init_profiler()
            return ProfileReqOutput(
                success=False,
                message=(
                    "Torch utilization timelines require both CPU and GPU "
                    "torch.profiler activities."
                ),
            )

        stage_str = f" for {stage.name}" if stage else ""
        stage_suffix = f"-{stage.name}" if stage else ""

        with_stack = self.torch_profiler_with_stack
        record_shapes = self.torch_profiler_record_shapes

        is_npu = _is_npu_runtime()
        activity_map = {
            "CPU": torch.profiler.ProfilerActivity.CPU,
            "GPU": torch.profiler.ProfilerActivity.CUDA,
        }
        if utilization_backend is not None and utilization_backend != "torch":
            torchprof_activities = []
            npu_prof_activities: list[str] = []
        elif is_npu:
            torchprof_activities = []
            npu_prof_activities = [
                a for a in activities if a in ("CPU", "GPU", "NPU")
            ]
        else:
            torchprof_activities = [
                activity_map[a] for a in activities if a in activity_map
            ]
            npu_prof_activities = []

        host_spans_started = False
        if npu_prof_activities:
            Path(self.profiler_output_dir).mkdir(parents=True, exist_ok=True)
            worker_name = f"{self.profile_id}-{self.profile_rank_tag}{stage_suffix}"
            try:
                self.npu_profiler = _npu_profiler_config(
                    output_dir=self.profiler_output_dir,
                    worker_name=worker_name,
                    activities=npu_prof_activities,
                    with_stack=with_stack,
                    record_shapes=record_shapes,
                )
                if self.npu_profiler is not None:
                    self.npu_profiler.start()
                    self._npu_raw_dir = getattr(
                        getattr(self.npu_profiler, "prof_if", None), "prof_path", None
                    )
            except Exception as exc:
                logger.exception("Failed to start Ascend NPU profiler")
                self.npu_profiler = None
                self._npu_raw_dir = None
                return ProfileReqOutput(
                    success=False,
                    message=f"Failed to start Ascend NPU profiler: {exc}",
                )
        if torchprof_activities:
            try:
                experimental_config = _all_thread_profile_config()
            except RuntimeError as exc:
                return ProfileReqOutput(
                    success=False,
                    message=f"This PyTorch runtime cannot provide all-thread phase profiling: {exc}",
                )
            self.torch_profiler = torch.profiler.profile(
                activities=torchprof_activities,
                with_stack=with_stack if with_stack is not None else True,
                record_shapes=record_shapes if record_shapes is not None else False,
                experimental_config=experimental_config,
            )
            self.torch_profiler.start()
            if self._host_spans is not None:
                self._host_spans.start()
                host_spans_started = True

        if timeline_window_active:
            # Start the window after torch.profiler is armed (so every torch
            # scope falls inside the trace) and before cudaProfilerStart().
            local_util_error: Exception | None = None
            if self._device is not None:
                try:
                    next_window_count = self._timeline_window_count + 1
                    if next_window_count > 1:
                        win_suffix = self.profile_id or f"w{next_window_count}"
                        self._device.start_utilization_window(window_id=win_suffix)
                    else:
                        self._device.start_utilization_window()
                except Exception as exc:
                    logger.exception("Failed to start utilization window")
                    local_util_error = exc
            any_util_error = self._profile_sync(
                local_error=local_util_error is not None
            )
            if any_util_error:
                if local_util_error is None and self._device is not None:
                    try:
                        self._device.abort_utilization_window()
                    except Exception:
                        logger.exception("Failed to unwind utilization window")
                if self.npu_profiler is not None:
                    try:
                        self.npu_profiler.stop()
                    except Exception:
                        logger.exception("Failed to stop NPU profiler on unwind")
                    finally:
                        self.npu_profiler = None
                        self._npu_raw_dir = None
                if self.torch_profiler is not None:
                    try:
                        self.torch_profiler.stop()
                    except Exception:
                        logger.exception("Failed to stop torch profiler on unwind")
                    finally:
                        self.torch_profiler = None
                if host_spans_started and self._host_spans is not None:
                    try:
                        self._host_spans.stop()
                    except Exception:
                        logger.exception("Failed to stop host spans on unwind")
                self.init_profiler()
                detail = (
                    f"{local_util_error}"
                    if local_util_error is not None
                    else "a peer rank failed to start the utilization window"
                )
                return ProfileReqOutput(
                    success=False,
                    message=f"Failed to start utilization window: {detail}. "
                    "Start a fresh engine/run to retry.",
                )
            self._timeline_window_started = True
            self._timeline_window_count += 1

        if "MEM" in activities:
            torch.cuda.memory._record_memory_history(max_entries=100000)

        if "CUDA_PROFILER" in activities:
            torch.cuda.cudart().cudaProfilerStart()

        if "EXPERT_LOAD" in activities:
            # Routing counts every route; the window starts from zero.
            self._device.reset_expert_load()

        if "PROTON" in activities:
            local_proton_error: Exception | None = None
            try:
                Path(self.profiler_output_dir).mkdir(parents=True, exist_ok=True)
                # Proton appends the output format extension (e.g. ".hatchet").
                proton_output = os.path.join(
                    self.profiler_output_dir,
                    f"{self.profile_id}-{self.profile_rank_tag}{stage_suffix}.proton",
                )
                start_profiling(profile_config_from_env(output=proton_output))
            except Exception as exc:
                logger.exception("Failed to start Proton profiling")
                local_proton_error = exc
            any_proton_error = self._profile_sync(
                local_error=local_proton_error is not None
            )
            if any_proton_error:
                if local_proton_error is None:
                    try:
                        stop_profiling()
                    except Exception:
                        logger.exception("Failed to stop Proton profiling on unwind")
                if timeline_window_active and self._device is not None:
                    try:
                        self._device.abort_utilization_window()
                    except Exception:
                        logger.exception(
                            "Failed to unwind utilization window after Proton failure"
                        )
                    self._timeline_window_started = False
                if self.npu_profiler is not None:
                    try:
                        self.npu_profiler.stop()
                    except Exception:
                        logger.exception("Failed to stop NPU profiler on unwind")
                    finally:
                        self.npu_profiler = None
                        self._npu_raw_dir = None
                if self.torch_profiler is not None:
                    try:
                        self.torch_profiler.stop()
                    except Exception:
                        logger.exception("Failed to stop torch profiler on unwind")
                    finally:
                        self.torch_profiler = None
                if host_spans_started and self._host_spans is not None:
                    try:
                        self._host_spans.stop()
                    except Exception:
                        logger.exception("Failed to stop host spans on unwind")
                if "CUDA_PROFILER" in activities:
                    try:
                        torch.cuda.cudart().cudaProfilerStop()
                    except Exception:
                        logger.exception("Failed to stop CUDA profiler on unwind")
                if "MEM" in activities:
                    torch.cuda.memory._record_memory_history(enabled=None)
                self.init_profiler()
                detail = (
                    f"{local_proton_error}"
                    if local_proton_error is not None
                    else "a peer rank failed to start Proton profiling"
                )
                return ProfileReqOutput(
                    success=False,
                    message=f"Failed to start Proton profiling: {detail}",
                )

        if "VIZTRACER" in activities:
            from viztracer import VizTracer

            Path(self.profiler_output_dir).mkdir(parents=True, exist_ok=True)
            self.viztracer = VizTracer(
                output_file=os.path.join(
                    self.profiler_output_dir,
                    f"{self.profile_id}-{self.profile_rank_tag}{stage_suffix}.viztracer.json",
                ),
                min_duration=int(
                    os.environ.get("TOKENSPEED_VIZTRACER_MIN_DURATION_US", "100")
                ),
                log_async=True,
            )
            self.viztracer.start()

        if activities:
            if activities != ["CUDA_PROFILER"]:
                logger.info(
                    f"Profiling starts{stage_str!s}. Traces will be saved to: "
                    f"{self.profiler_output_dir!s} (with profile id: "
                    f"{self.profile_id!s})",
                )
            self._active_utilization_backend = utilization_backend
            self._active_utilization_window = timeline_window_active
            self._window_state_bound = True
            self.profile_in_progress = True

        return ProfileReqOutput(success=True, message="Succeeded")

    def _profile_sync(self, *, local_error: bool = False) -> bool:
        """Rendezvous the attention TP peers without touching the device.

        Not ``torch.distributed.barrier``: it prefers
        ``group.bound_device_id`` over its CPU branch, and
        ``DistributedInitializer`` binds ``cuda:N`` to every group -- including
        the gloo ones -- to force eager NCCL init, so a gloo barrier allocates
        ``aten.empty`` on CUDA. An all-reduce over a preallocated CPU tensor
        rendezvouses identically and allocates nothing.

        Returns True if this rank or any peer reported ``local_error``.
        """
        if self.attn_tp_size == 1:
            return local_error
        self._profile_sync_buf[0] = int(local_error)
        torch.distributed.all_reduce(
            self._profile_sync_buf, group=self.attn_tp_cpu_group
        )
        return bool(self._profile_sync_buf.item())

    def stop_profile(self, stage: ForwardMode | None = None) -> ProfileReqOutput | None:
        if not self.profile_in_progress:
            return ProfileReqOutput(
                success=False,
                message="Profiling is not in progress. Call /start_profile first.",
            )

        try:
            Path(self.profiler_output_dir).mkdir(parents=True, exist_ok=True)

            stage_suffix = f"-{stage.name}" if stage else ""
            logger.info(f"Stop profiling{stage_suffix!s}...")

            if getattr(self, "_window_state_bound", False):
                utilization_backend = self._active_utilization_backend
                utilization_window_active = self._active_utilization_window
            else:
                utilization_backend = (
                    self._active_utilization_backend
                    if self._active_utilization_backend is not None
                    else self._configured_utilization_backend()
                )
                utilization_window_active = self._active_utilization_window or bool(
                    os.environ.get("TOKENSPEED_TIMELINE_CONFIG")
                )
            utilization_stopped = False
            torch_util_error: Exception | None = None
            peer_torch_util_error = False
            util_error: Exception | None = None
            peer_util_error = False

            if self.npu_profiler is not None:
                try:
                    raw_dir = self._npu_raw_dir or getattr(
                        getattr(self.npu_profiler, "prof_if", None), "prof_path", None
                    )
                    self.npu_profiler.stop()
                    if (
                        raw_dir
                        and os.path.isdir(raw_dir)
                        and os.environ.get(
                            "TOKENSPEED_NPU_PROFILER_ASYNC_ANALYSE", "1"
                        )
                        != "0"
                    ):
                        self._npu_analyse_threads = [
                            t for t in self._npu_analyse_threads if t.is_alive()
                        ]
                        self._npu_analyse_threads.append(
                            _spawn_npu_async_analyse(raw_dir)
                        )
                finally:
                    self.npu_profiler = None
                    self._npu_raw_dir = None
                    self._profile_sync()

            if self.torch_profiler is not None:
                try:
                    self.torch_profiler.stop()
                    if utilization_backend == "torch":
                        utilization_stopped = True
                        if self._device is not None:
                            try:
                                if self._timeline_window_count > 1:
                                    win_suffix = (
                                        self.profile_id
                                        or f"w{self._timeline_window_count}"
                                    )
                                    self._device.stop_utilization_window(
                                        suffix=win_suffix
                                    )
                                else:
                                    self._device.stop_utilization_window()
                            except Exception as exc:
                                logger.exception(
                                    "Failed to stop Torch utilization window"
                                )
                                torch_util_error = exc
                    trace_path = os.path.join(
                        self.profiler_output_dir,
                        f"{self.profile_id}-{self.profile_rank_tag}{stage_suffix}.trace.json.gz",
                    )
                    if self._host_spans is None:
                        self.torch_profiler.export_chrome_trace(trace_path)
                    else:
                        spans, threads = self._host_spans.stop()
                        _export_with_host_spans(
                            self.torch_profiler,
                            trace_path,
                            spans,
                            threads,
                            os.getpid(),
                        )
                    if (
                        utilization_backend == "torch"
                        and self._device is not None
                        and torch_util_error is None
                    ):
                        try:
                            summary_path = (
                                self._device.annotate_utilization_torch_trace(
                                    trace_path
                                )
                            )
                            if summary_path is not None:
                                logger.info(
                                    f"Annotated torch trace {trace_path} with Op/Layer MFU & MBU; "
                                    f"summary written to {summary_path}"
                                )
                        except Exception as exc:
                            logger.exception(
                                "Failed to annotate torch trace with utilization metrics"
                            )
                            torch_util_error = exc
                finally:
                    peer_torch_util_error = self._profile_sync(
                        local_error=torch_util_error is not None
                    )

            if (
                self.profiler_activities is not None
                and "MEM" in self.profiler_activities
            ):
                memory_profile_path = os.path.join(
                    self.profiler_output_dir,
                    f"{self.profile_id}-{self.profile_rank_tag}-memory{stage_suffix}.pickle",
                )
                torch.cuda.memory._dump_snapshot(memory_profile_path)
                torch.cuda.memory._record_memory_history(enabled=None)

            if not utilization_stopped and utilization_window_active:
                try:
                    if self._device is not None:
                        if self._timeline_window_count > 1:
                            win_suffix = (
                                self.profile_id or f"w{self._timeline_window_count}"
                            )
                            self._device.stop_utilization_window(suffix=win_suffix)
                        else:
                            self._device.stop_utilization_window()
                except Exception as exc:
                    logger.exception("Failed to stop utilization window")
                    util_error = exc
                finally:
                    peer_util_error = self._profile_sync(
                        local_error=util_error is not None
                    )

            if "CUDA_PROFILER" in self.profiler_activities:
                torch.cuda.cudart().cudaProfilerStop()

            if "EXPERT_LOAD" in self.profiler_activities:
                # Per-rank, unreduced (a collective here would wait on DP peers);
                # the ranks' records are summed when the directory is consumed.
                record_path = os.path.join(
                    self.profiler_output_dir,
                    f"{self.profile_id}-{self.profile_rank_tag}{stage_suffix}"
                    f"{EXPERT_LOAD_RECORD_SUFFIX}",
                )
                record = self._device.dump_expert_load(record_path)
                logger.info(
                    f"Expert load: {int(record['physical_count'].sum())} routes counted "
                    f"on EP rank {record['ep_rank']} written to {record_path}; pass the "
                    "directory to --init-expert-location to merge every rank's record"
                )

            proton_error: Exception | None = None
            if "PROTON" in self.profiler_activities:
                # Finalizes the session and writes the profile now, while this
                # process is still alive (shutdown is SIGKILL; no atexit).
                try:
                    stop_profiling()
                except Exception as exc:
                    logger.exception("Failed to finalize Proton profiling")
                    proton_error = exc
                finally:
                    # Do not reply until every TP peer has finished writing.
                    self._profile_sync()

            if "VIZTRACER" in self.profiler_activities and self.viztracer is not None:
                self.viztracer.stop()
                self.viztracer.save()
                self.viztracer = None

            if self.profiler_activities and self.profiler_activities != [
                "CUDA_PROFILER"
            ]:
                logger.info(
                    f"Profiling done. Traces are saved to: {self.profiler_output_dir!s}",
                )

            if torch_util_error is not None:
                return ProfileReqOutput(
                    success=False,
                    message=f"Failed to finalize Torch utilization profiling: {torch_util_error}",
                )
            if peer_torch_util_error:
                return ProfileReqOutput(
                    success=False,
                    message="Failed to finalize Torch utilization profiling on a peer rank.",
                )
            if util_error is not None:
                return ProfileReqOutput(
                    success=False,
                    message=f"Failed to finalize utilization profiling: {util_error}",
                )
            if peer_util_error:
                return ProfileReqOutput(
                    success=False,
                    message="Failed to finalize utilization profiling on a peer rank.",
                )
            if proton_error is not None:
                return ProfileReqOutput(
                    success=False,
                    message=f"Failed to finalize Proton profiling: {proton_error}",
                )
            return ProfileReqOutput(success=True, message="Succeeded.")
        finally:
            self.torch_profiler = None
            self.npu_profiler = None
            self._npu_raw_dir = None
            self.profile_in_progress = False
            self.profiler_start_forward_ct = None
            self._active_utilization_backend = None
            self._active_utilization_window = False
            self._timeline_window_started = False
            self._window_state_bound = False

    def _profile_batch_predicate(self, forward_mode=None):
        """Check and toggle profiling based on forward step count.

        Args:
            forward_mode: Optional ForwardMode for stage-based profiling.
                Not needed for step-count-based profiling.
        """
        if self.profile_by_stage and forward_mode is not None:
            if forward_mode.is_extend_or_mixed():
                if self.profiler_prefill_ct == 0:
                    start_res = self.start_profile(forward_mode)
                    if start_res is not None and not start_res.success:
                        return
                self.profiler_prefill_ct += 1
                if self.profiler_prefill_ct > self.profiler_target_prefill_ct:
                    if self.profile_in_progress:
                        self.stop_profile(stage=ForwardMode.EXTEND)
            elif forward_mode.is_decode():
                if self.profiler_decode_ct == 0:
                    if self.profile_in_progress:
                        self.stop_profile(ForwardMode.EXTEND)
                    start_res = self.start_profile(forward_mode)
                    if start_res is not None and not start_res.success:
                        return
                self.profiler_decode_ct += 1
                if self.profiler_decode_ct > self.profiler_target_decode_ct:
                    if self.profile_in_progress:
                        self.stop_profile(stage=ForwardMode.DECODE)
            elif forward_mode.is_idle():
                pass
        else:
            if (
                self.profiler_target_forward_ct
                and self.profiler_target_forward_ct <= self.forward_ct
            ):
                self.stop_profile()
            if (
                self.profiler_start_forward_ct
                and self.profiler_start_forward_ct == self.forward_ct
            ):
                self.start_profile()

    def profile(self, recv_req: ProfileReq):
        if recv_req.type == ProfileReqType.START_PROFILE:
            res = self.init_profile(
                recv_req.output_dir,
                recv_req.start_step,
                recv_req.num_steps,
                recv_req.activities,
                recv_req.with_stack,
                recv_req.record_shapes,
                recv_req.profile_by_stage,
                recv_req.profile_id,
            )
            if not res.success or recv_req.profile_by_stage or recv_req.start_step:
                return res
            return self.start_profile()
        else:
            return self.stop_profile()
