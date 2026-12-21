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

"""Bounded utilization observation of the runtime's actual eager/graph path."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import tempfile
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch
from tokenspeed_kernel.op_profile import CostRegistry, ProfileSession
from tokenspeed_kernel.profile_costs import default_cost_registry
from tokenspeed_kernel.profile_nvtx import (
    GraphCapture,
    GraphNodes,
    GraphReplayCollector,
    NvtxTimeline,
    NvtxUnavailableError,
    ProfileStep,
    ProfileWindow,
)
from tokenspeed_kernel.profile_utilization import HardwareProfile, annotate_torch_trace

from tokenspeed.runtime.utils.host_sync import allow_host_sync


@runtime_checkable
class _CostProvider(Protocol):
    def configure_utilization_profile(
        self, costs: CostRegistry, *, hbm_policy: str
    ) -> dict: ...


@dataclass(frozen=True)
class UtilizationProfileConfig:
    run_id: str
    output_dir: str
    hardware: str
    layers: str
    start_step: int
    num_steps: int
    max_scopes: int
    hbm_policy: str
    backend: str
    cuda_runtime_library: str | None = None
    cupti_library: str | None = None
    max_metadata_bytes: int = 1 << 20
    metadata_slots: int = 8
    ranks: list[int] | None = None

    def __post_init__(self):
        for name in (
            "start_step",
            "num_steps",
            "max_scopes",
            "max_metadata_bytes",
            "metadata_slots",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            not isinstance(self.run_id, str)
            or not self.run_id
            or not self.output_dir
            or self.hbm_policy not in {"logical_io_once", "unavailable"}
        ):
            raise ValueError("Explicit run/output/HBM policy required")
        if self.backend not in {"torch", "nvtx", "cupti"}:
            raise ValueError("backend must be 'torch', 'nvtx', or 'cupti'")
        if self.ranks is not None and (
            not self.ranks
            or any(type(r) is not int or r < 0 for r in self.ranks)
            or len(set(self.ranks)) != len(self.ranks)
        ):
            raise ValueError("ranks must contain distinct nonnegative integers")


class RuntimeUtilizationProfile:
    """One configured rank; preserves computation and exposes exact result IDs."""

    def __init__(
        self,
        config,
        *,
        model,
        model_id: str,
        rank: int,
        graph_enabled: bool = False,
        mapping=None,
    ):
        self.config, self.model, self.model_id, self.rank = (
            config,
            model,
            model_id,
            rank,
        )
        self.graph_enabled = graph_enabled
        self.hardware = HardwareProfile.from_file(config.hardware)
        self.output = Path(config.output_dir) / f"rank-{rank}.metrics.json"
        self.costs = default_cost_registry(hbm_policy=config.hbm_policy)
        layers = model.get_submodule(config.layers)
        if not isinstance(layers, torch.nn.ModuleList) or not len(layers):
            raise ValueError("layers must name a nonempty ModuleList of decoder layers")
        self.modules = [
            (model, None, type(model).__name__),
            *(
                (layer, idx, f"{config.layers}.{idx}")
                for idx, layer in enumerate(layers)
            ),
        ]
        self._next_layer_id = len(layers)
        self._attached_draft_ids: set[int] = set()
        self._validated_hardware: dict[int, HardwareProfile] = {}
        payload = asdict(config)
        contents = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        self.profile_config_sha256 = hashlib.sha256(contents.encode()).hexdigest()
        self.static_metadata = {
            "profile_config_sha256": self.profile_config_sha256,
            "attention_tp_size": mapping.attn.tp_size if mapping is not None else None,
            "dcp_size": mapping.attn.kvp_size if mapping is not None else None,
            "expert_tp_size": mapping.moe.tp_size if mapping is not None else None,
            "expert_ep_size": mapping.moe.ep_size if mapping is not None else None,
        }
        if isinstance(model, _CostProvider):
            self.static_metadata.update(
                model.configure_utilization_profile(
                    self.costs, hbm_policy=config.hbm_policy
                )
            )
        self._captures: dict[tuple, GraphCapture] = {}
        self._capture_sequence = 0
        self._nodes: GraphNodes | Any | None = None
        self._cupti: Any | None = None
        self._cupti_summary: dict | None = None
        self._cupti_trace_path: Path | None = None
        if config.backend == "cupti":
            from tokenspeed_kernel.profile_cupti import CuptiTimelineSession

            self._cupti = CuptiTimelineSession(
                run_id=config.run_id,
                rank=rank,
                hardware=self.hardware,
                costs=self.costs,
                max_metadata_bytes=config.max_metadata_bytes,
                metadata_slots=config.metadata_slots,
            )
            self._nodes = self._cupti.nodes
        self._replays: GraphReplayCollector | None = None
        self.current_step: ProfileStep | None = None
        self._window = ProfileWindow(
            start_step=config.start_step, num_steps=config.num_steps
        )
        self.session = self._session("eager")
        self._eager_stack: ExitStack | None = None
        self._eager_stream: torch.cuda.Stream | None = None
        self._torch_report: dict | None = None
        self._deferred_finish_error: BaseException | None = None
        self._eager_unavailable: str | None = None
        self._finished = self._capture_collection_started = False
        directory = Path(config.output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / f"rank-{rank}.config.json").open("x") as stream:
            json.dump(
                {
                    "schema": "tokenspeed.profile_config/v1",
                    "run_id": config.run_id,
                    "rank": rank,
                    "config": payload,
                    "contents": contents,
                    "sha256": self.profile_config_sha256,
                    "hardware": asdict(self.hardware),
                    "graph_enabled": graph_enabled,
                    "static_metadata": self.static_metadata,
                },
                stream,
                allow_nan=False,
            )

    def _session(self, suffix: str) -> ProfileSession:
        return ProfileSession(
            run_id=(
                self.config.run_id
                if suffix == "eager"
                else f"{self.config.run_id}:{suffix}"
            ),
            model_id=self.model_id,
            rank=self.rank,
            backend=(
                "none"
                if self.graph_enabled or self.config.backend == "cupti"
                else self.config.backend
            ),
            max_metadata_bytes=self.config.max_metadata_bytes,
        )

    def _validated_hardware_for(self, device) -> HardwareProfile:
        dev_idx = torch.device(device).index
        if dev_idx is None:
            dev_idx = torch.cuda.current_device()
        cached = self._validated_hardware.get(dev_idx)
        if cached is None:
            cached = self.hardware.validate_cuda_device(dev_idx)
            self._validated_hardware[dev_idx] = cached
            self.hardware = cached
        return cached

    def _collector(self) -> GraphReplayCollector:
        if self._replays is None:
            self._replays = GraphReplayCollector(
                output=Path(self.config.output_dir) / f"rank-{self.rank}.replays.jsonl",
                metadata_slots=self.config.metadata_slots,
                max_metadata_bytes=self.config.max_metadata_bytes,
                max_steps=self.config.num_steps,
                profile_config_sha256=self.profile_config_sha256,
            )
        return self._replays

    def attach_draft_model(
        self, draft_model: torch.nn.Module, *, layers_attr: str = "layers"
    ) -> None:
        """Also observe a speculative draft model and its decoder layers."""
        if id(draft_model) in self._attached_draft_ids:
            return
        self._attached_draft_ids.add(id(draft_model))
        if isinstance(draft_model, _CostProvider):
            self.static_metadata.update(
                draft_model.configure_utilization_profile(
                    self.costs, hbm_policy=self.config.hbm_policy
                )
            )
        self.modules.append((draft_model, None, type(draft_model).__name__))
        try:
            draft_layers = draft_model.get_submodule(layers_attr)
        except AttributeError:
            draft_layers = None
        if isinstance(draft_layers, torch.nn.ModuleList) and len(draft_layers):
            base = self._next_layer_id
            for idx, layer in enumerate(draft_layers):
                self.modules.append((layer, base + idx, f"draft.layers.{idx}"))
            self._next_layer_id = base + len(draft_layers)

    def _watch_modules(self, stack: ExitStack, session: ProfileSession) -> None:
        for module, layer_id, name in self.modules:
            stack.enter_context(
                session.watch_module(module, layer_id=layer_id, name=name)
            )

    @staticmethod
    def _close_stack(stack: ExitStack, error: BaseException | None) -> None:
        if error is None:
            stack.close()
        else:
            stack.__exit__(type(error), error, error.__traceback__)

    @classmethod
    def from_env(
        cls,
        *,
        model,
        model_id,
        rank,
        device,
        enforce_eager,
        disable_prefill_graph,
        speculative,
        mapping=None,
    ):
        path = os.environ.get("TOKENSPEED_TIMELINE_CONFIG")
        if not path:
            return None
        if torch.device(device).type != "cuda" or torch.version.hip is not None:
            raise ValueError("Native utilization timelines require NVIDIA CUDA")
        data = json.loads(Path(path).read_text())
        if isinstance(data, dict) and {"library", "nvtx_library"} & data.keys():
            raise ValueError("Remove the legacy library or nvtx_library field")
        try:
            config = UtilizationProfileConfig(**data)
        except TypeError as exc:
            raise ValueError("Missing or unknown timeline config field") from exc
        if torch.distributed.is_initialized():
            from tokenspeed_kernel.profile_communication import (
                bind_communication_profile,
            )

            from tokenspeed.runtime.distributed.process_group_manager import (
                process_group_manager as pg_manager,
            )

            world_ranks = (
                tuple(mapping.world_group)
                if mapping is not None
                else tuple(range(torch.distributed.get_world_size()))
            )
            bind_communication_profile(
                run_id=config.run_id,
                config=asdict(config),
                rank=rank,
                device=device,
                cpu_group=pg_manager.get_process_group("gloo", world_ranks),
            )
        if config.ranks is not None and rank not in config.ranks:
            return None
        if config.backend == "torch" and not enforce_eager:
            raise ValueError(
                "Torch utilization timelines require --enforce-eager "
                "(Kineto does not expose per-node CUDA graph attribution)"
            )
        if (
            config.backend == "nvtx"
            and not enforce_eager
            and (not config.cuda_runtime_library or not config.cupti_library)
        ):
            raise ValueError(
                "Graph profiles require explicit CUDA runtime and loaded profiler CUPTI libraries"
            )
        return cls(
            config,
            model=model,
            model_id=model_id,
            rank=rank,
            graph_enabled=not enforce_eager,
            mapping=mapping,
        )

    def start_capture_collection(self, *, batch_size):
        if (
            not self.graph_enabled
            or self.config.backend == "cupti"
            or batch_size != 1
            or self._capture_collection_started
        ):
            return
        torch.cuda.profiler.start()
        self._capture_collection_started = True

    def start_window(self) -> bool:
        if (
            self.hardware.schema_version == 2
            and torch.cuda.is_available()
            and torch.cuda.is_initialized()
        ):
            self._validated_hardware_for(torch.cuda.current_device())
        self._deferred_finish_error = None
        self._eager_unavailable = None
        if self._window.selected >= self.config.num_steps:
            self._window = ProfileWindow(
                start_step=self.config.start_step, num_steps=self.config.num_steps
            )
            self._finished = False
        collector = self._collector()
        if self._cupti is not None:
            self._cupti.start()
        self._window.start()
        try:
            collector.emit(
                {
                    "event": "window_started",
                    "run_id": self.config.run_id,
                    "rank": self.rank,
                    "start_step": self.config.start_step,
                    "num_steps": self.config.num_steps,
                }
            )
        except Exception:
            self._window.stop()
            if self._cupti is not None:
                self._cupti.abort()
            raise
        return self._capture_collection_started

    def abort_window(self) -> None:
        """Idempotently unwind a started profiling window without exporting reports."""
        self._window.stop()
        if self._cupti is not None:
            self._cupti.abort()
        if self._eager_stack is not None:
            try:
                self._finish_eager(RuntimeError("profiling window aborted"))
            except Exception:
                pass

    def stop_window(self, *, suffix: str | None = None):
        self._window.stop()
        try:
            self._finish_eager(None)
        finally:
            if self._deferred_finish_error is not None:
                err, self._deferred_finish_error = self._deferred_finish_error, None
                if self._cupti is not None:
                    self._cupti.abort()
                raise err
        tag = f"rank-{self.rank}.{suffix}" if suffix else f"rank-{self.rank}"
        if self._cupti is not None:
            out_dir = Path(self.config.output_dir)
            trace_path = out_dir / f"{tag}.cupti.trace.json.gz"
            summary_path = out_dir / f"{tag}.cupti-utilization.json"
            with allow_host_sync("flush CUPTI activity and export Perfetto trace"):
                self._cupti_summary = self._cupti.stop_and_export(
                    trace_path=trace_path, summary_path=summary_path
                )
            self._cupti_trace_path = trace_path
        report = {
            "schema": "tokenspeed.profile_window/v1",
            "run_id": self.config.run_id,
            "rank": self.rank,
            "start_step": self.config.start_step,
            "num_steps": self.config.num_steps,
            "observed_serving_steps": self._window.observed,
            **self._collector().flush_ready(),
        }
        if self._cupti_trace_path is not None:
            report["cupti_trace_path"] = str(self._cupti_trace_path)
        with (Path(self.config.output_dir) / f"{tag}.window.json").open(
            "x"
        ) as stream:
            json.dump(report, stream, allow_nan=False)
        return report

    def begin_step(self, *, step, request_ids, pool_indices):
        if not self._window.select():
            return None
        return ProfileStep(
            owner=self._collector(),
            run_id=self.config.run_id,
            rank=self.rank,
            serving_step=step,
            request_ids=tuple(request_ids),
            pool_indices=tuple(pool_indices),
        )

    @contextmanager
    def capture(self, *, graph_key, batch_size, query_width, storage_region=None):
        if not self.graph_enabled or (
            self.config.backend != "cupti" and batch_size != 1
        ):
            yield
            return
        if self._nodes is None:
            self._nodes = GraphNodes(
                cuda_runtime_library=self.config.cuda_runtime_library,
                cupti_library=self.config.cupti_library,
            )
        self._collector()
        hardware = self._validated_hardware_for(torch.cuda.current_device())
        self._capture_sequence += 1
        capture_id = f"{self.config.run_id}:r{self.rank}:c{self._capture_sequence}"
        with storage_region() if storage_region is not None else nullcontext():
            capture = GraphCapture(
                session=self._session(capture_id),
                costs=self.costs,
                hardware=hardware,
                capture_id=capture_id,
                graph_key=graph_key,
                nodes=self._nodes,
                max_metadata_bytes=self.config.max_metadata_bytes,
                max_scopes=self.config.max_scopes,
                metadata={
                    **self.static_metadata,
                    "run_id": self.config.run_id,
                    "logical_batch": batch_size,
                    "query_width": query_width,
                },
                output=Path(self.config.output_dir)
                / f"rank-{self.rank}.capture-{self._capture_sequence}.json",
                modules=self.modules,
            )
        with capture:
            yield
        self._captures[graph_key] = capture

    def replay(
        self, *, graph_key, batch_size, padded_batch_size, query_width, query_shard
    ):
        if self.current_step is None:
            return nullcontext()
        geometry = {
            "batch_size": batch_size,
            "padded_batch_size": padded_batch_size,
            "query_width": query_width,
            "query_shard": query_shard is not None,
        }
        if self._cupti is not None:
            capture = self._captures.get(graph_key)
            self.current_step.capture = capture
            self.current_step.geometry = geometry
            if capture is None:
                self.current_step.unavailable("no_graph_metadata_for_step")
                return nullcontext()
            return self._cupti.replay_scope(
                step_id=self.current_step.step_id,
                iter_id=self.current_step.serving_step,
                capture=capture,
                geometry=geometry,
            )
        return self._collector().replay(
            self.current_step,
            self._captures.get(graph_key),
            geometry=geometry,
        )

    def release_graphs(self):
        self._captures.clear()

    def close(self) -> None:
        """Drain pending profile work and release collector and capture resources."""
        errors: list[Exception] = []
        self._window.stop()
        if self._eager_stack is not None:
            try:
                self._finish_eager(
                    RuntimeError("utilization window closed before completion")
                )
            except Exception as exc:
                errors.append(exc)
        if self._cupti is not None:
            try:
                self._cupti.abort()
            except Exception as exc:
                errors.append(exc)
        self.release_graphs()
        if self._replays is not None:
            try:
                self._replays.close()
            except Exception as exc:
                errors.append(exc)
            self._replays = None
        if errors:
            if len(errors) == 1:
                raise errors[0]
            raise ExceptionGroup("utilization profile close failed", errors)

    @contextmanager
    def eager(self, *, batch_size, input_tokens, decode_query_width, query_sharded):
        step = self.current_step
        if step is None or self._finished:
            yield
            return
        metadata = {**self.static_metadata, "logical_batch": batch_size}
        metadata["logical_tokens"] = input_tokens
        if not query_sharded:
            if batch_size == 1:
                metadata["query_width"] = input_tokens
            elif (
                decode_query_width is not None
                and input_tokens == batch_size * decode_query_width
            ):
                metadata["query_width"] = decode_query_width
        elif batch_size == 1:
            metadata["query_width"] = input_tokens
        if self._cupti is not None:
            session = self._session(f"eager:{step.serving_step}")
            observer = self._cupti.make_eager_observer(
                max_metadata_bytes=self.config.max_metadata_bytes
            )
            with ExitStack() as stack:
                self._watch_modules(stack, session)
                stack.enter_context(session.observe(observer))
                with session.iteration(iter_id=step.serving_step, metadata=metadata):
                    yield
            if step.unavailable_reason is None:
                self._cupti.register_pending_eager(session, observer)
                step.bind_shared_eager("cupti")
            else:
                observer.discard()
            return
        if not self.graph_enabled:
            with self.session.batch_metadata(metadata):
                yield
            return
        session = self._session(f"eager:{step.serving_step}")
        session.backend = "nvtx"
        with step.owner.reserve_eager_metadata(step) as reserved:
            if not reserved:
                yield
                return
            with ExitStack() as stack:
                stream = torch.cuda.current_stream()
                hardware = (
                    self._validated_hardware_for(stream.device)
                    if self.hardware.schema_version == 2
                    else self.hardware
                )
                timeline = NvtxTimeline(
                    session,
                    costs=self.costs,
                    hardware=hardware,
                    stream=stream,
                    max_scopes=self.config.max_scopes,
                    output=Path(self.config.output_dir)
                    / f"rank-{self.rank}.step-{step.serving_step}.eager.json",
                    max_metadata_bytes=self.config.max_metadata_bytes,
                    eager_step={
                        **step.identity(),
                        "profile_config_sha256": self.profile_config_sha256,
                    },
                    serving=True,
                )
                try:
                    stack.enter_context(timeline)
                except NvtxUnavailableError as error:
                    step.unavailable(f"eager_native_nvtx_unavailable: {error}")
                    yield
                    return
                self._watch_modules(stack, session)
                with session.iteration(iter_id=step.serving_step, metadata=metadata):
                    yield
            if step.unavailable_reason is None:
                step.bind_eager_timeline(timeline)

    def _start_eager(self):
        is_torch = self.config.backend == "torch"
        if is_torch and torch.cuda.is_available() and torch.cuda.is_initialized():
            self._validated_hardware_for(torch.cuda.current_device())
        stream = None if is_torch else torch.cuda.current_stream()
        hardware = (
            self._validated_hardware_for(stream.device)
            if not is_torch and self.hardware.schema_version == 2
            else self.hardware
        )
        with ExitStack() as stack:
            self._watch_modules(stack, self.session)
            if not is_torch:
                try:
                    stack.enter_context(
                        NvtxTimeline(
                            self.session,
                            costs=self.costs,
                            hardware=hardware,
                            stream=stream,
                            max_scopes=self.config.max_scopes,
                            output=self.output,
                            max_metadata_bytes=self.config.max_metadata_bytes,
                            serving=True,
                        )
                    )
                except NvtxUnavailableError as error:
                    self._eager_unavailable = f"eager_native_nvtx_unavailable: {error}"
                    return
            self._eager_stream = stream
            self._eager_stack = stack.pop_all()

    def _finish_eager(self, error: BaseException | None):
        stack, self._eager_stack = self._eager_stack, None
        stream, self._eager_stream = self._eager_stream, None
        if stack is None:
            return
        self._finished = True
        if self.config.backend == "torch":
            try:
                self._close_stack(stack, error)
            finally:
                if error is None and (self.session.ops or self.session.layers):
                    with allow_host_sync(
                        "resolve deferred torch utilization metadata after profiling"
                    ):
                        self._torch_report = self.session.report(costs=self.costs)
                    with self.output.open("x") as stream_out:
                        json.dump(self._torch_report, stream_out, allow_nan=False)
            return
        with (
            torch.cuda.stream(stream) if stream is not None else nullcontext(),
            allow_host_sync("finalize eager utilization metadata after its last batch"),
        ):
            self._close_stack(stack, error)

    def annotate_torch_trace_file(self, trace_path: str | Path) -> Path | None:
        """Overlay Op/Layer/Model MFU & MBU tracks onto an exported torch Chrome trace."""
        if self.config.backend != "torch" or self._torch_report is None:
            return None
        path = Path(trace_path)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as source:
            raw_text = source.read()
        try:
            trace_payload = json.loads(raw_text)
        except json.JSONDecodeError:
            # PyTorch Kineto does not escape '"' inside record_function names
            # such as tokenspeed.forward.v1:{"mode":"EXTEND",...}.
            repaired = re.sub(
                r'"name": "(tokenspeed\.forward\.v1:\{.*?\})", "pid":',
                lambda m: '"name": ' + json.dumps(m.group(1)) + ', "pid":',
                raw_text,
            )
            trace_payload = json.loads(repaired)
        annotated = annotate_torch_trace(
            self._torch_report, trace_payload, self.hardware
        )
        summary_path = (
            Path(self.config.output_dir) / f"rank-{self.rank}.torch-utilization.json"
        )
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
        os.close(fd)
        tmp_path = Path(tmp_name)
        summary_written = False
        try:
            with opener(tmp_path, "wt", encoding="utf-8") as sink:
                json.dump(annotated, sink, allow_nan=False)
            with summary_path.open("x", encoding="utf-8") as sink:
                json.dump(
                    {
                        "schema": "tokenspeed.torch_utilization/v1",
                        "run_id": self.config.run_id,
                        "rank": self.rank,
                        "trace_path": str(path.resolve()),
                        "hardware": asdict(self.hardware),
                        "scopes": annotated["tokenspeed"]["scopes"],
                    },
                    sink,
                    allow_nan=False,
                )
                summary_written = True
            os.replace(tmp_path, path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            if summary_written:
                summary_path.unlink(missing_ok=True)
            raise
        return summary_path

    @contextmanager
    def iteration(self, *, step: int, identity: ProfileStep | None = None):
        previous, self.current_step = self.current_step, identity
        try:
            if identity is None or self.graph_enabled or self._cupti is not None or self._finished:
                yield
                return
            if self._eager_stack is None and self._eager_unavailable is None:
                self._start_eager()
            if self._eager_unavailable is not None:
                identity.unavailable(self._eager_unavailable)
                yield
                return
            with self.session.iteration(iter_id=step, metadata=self.static_metadata):
                yield
            if identity.unavailable_reason is None:
                identity.bind_shared_eager(self.config.backend)
            if self._window.selected >= self.config.num_steps:
                try:
                    self._finish_eager(None)
                except OSError as exc:
                    self._deferred_finish_error = exc
        except BaseException as error:
            try:
                self._finish_eager(error)
            except OSError as exc:
                self._deferred_finish_error = exc
            raise
        finally:
            self.current_step = previous
