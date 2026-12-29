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
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch
from tokenspeed_kernel.op_profile import CostRegistry, ProfileSession
from tokenspeed_kernel.profile_costs import default_cost_registry
from tokenspeed_kernel.profile_utilization import (
    GraphReplayCollector,
    HardwareProfile,
    ProfileStep,
    ProfileWindow,
    annotate_torch_trace,
)
from tokenspeed_kernel.timeline_backend import (
    EagerProfileObserver,
    EagerTimelineBackend,
    get_timeline_backend,
    list_timeline_backends,
)

from tokenspeed.runtime.utils.host_sync import allow_host_sync

if TYPE_CHECKING:
    from tokenspeed_kernel.profile_cupti import GraphCapture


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
    max_metadata_bytes: int = 1 << 20
    metadata_slots: int = 8
    ranks: list[int] | None = None
    async_export: bool = False
    allow_repeatable_windows: bool = True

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
        if get_timeline_backend(self.backend) is None:
            registered = ", ".join(repr(b) for b in list_timeline_backends())
            raise ValueError(
                f"backend must be a registered timeline backend ({registered})"
            )
        if self.ranks is not None and (
            not self.ranks
            or any(type(r) is not int or r < 0 for r in self.ranks)
            or len(set(self.ranks)) != len(self.ranks)
        ):
            raise ValueError("ranks must contain distinct nonnegative integers")


@dataclass(frozen=True)
class _DeviceRef:
    type: str
    index: int | None = None

    def __str__(self) -> str:
        return self.type if self.index is None else f"{self.type}:{self.index}"


def _parse_device(device: Any) -> tuple[str, int | None]:
    if isinstance(device, int):
        return "cuda", device
    if isinstance(device, str):
        base, sep, idx_text = device.partition(":")
        if base == "npu":
            return "npu", int(idx_text) if sep and idx_text else None
        dev = torch.device(device)
        return dev.type, dev.index
    dev_type = getattr(device, "type", None)
    if isinstance(dev_type, str):
        return dev_type, getattr(device, "index", None)
    dev = torch.device(device)
    return dev.type, dev.index


class RuntimeUtilizationProfile:
    """One configured rank; preserves computation and exports Op/Layer/Model utilization."""

    def __init__(
        self,
        config,
        *,
        model,
        model_id: str,
        rank: int,
        graph_enabled: bool = False,
        mapping=None,
        device: Any = "cuda",
    ):
        self.config, self.model, self.model_id, self.rank = (
            config,
            model,
            model_id,
            rank,
        )
        self._device_type, self._device_index = _parse_device(device)
        try:
            self.device: Any = torch.device(device)
        except RuntimeError:
            self.device = _DeviceRef(self._device_type, self._device_index)
        self.graph_enabled = graph_enabled
        self.hardware = HardwareProfile.from_file(config.hardware)
        self.output = Path(config.output_dir) / f"rank-{rank}.metrics.json"
        self.costs = default_cost_registry(hbm_policy=config.hbm_policy)
        layers = model.get_submodule(config.layers)
        if not isinstance(layers, torch.nn.ModuleList) or not len(layers):
            raise ValueError("layers must name a nonempty ModuleList of decoder layers")
        target_name = type(model).__name__
        self.modules = [
            (model, None, target_name),
            *(
                (layer, idx, f"{config.layers}.{idx}")
                for idx, layer in enumerate(layers)
            ),
        ]
        self._module_model_names: dict[int, str] = {
            id(model): target_name,
            **{id(layer): target_name for layer in layers},
        }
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
        self._nodes: Any | None = None
        self._cupti: Any | None = None
        self._cupti_summary: dict | None = None
        self._cupti_trace_path: Path | None = None
        self._backend_spec = get_timeline_backend(config.backend)
        if self._backend_spec is not None and self._backend_spec.factory is not None:
            factory_kwargs: dict[str, Any] = {
                "run_id": config.run_id,
                "rank": rank,
                "hardware": self.hardware,
                "costs": self.costs,
                "max_metadata_bytes": config.max_metadata_bytes,
                "metadata_slots": config.metadata_slots,
            }
            if self._device_type == "npu":
                factory_kwargs["output_dir"] = config.output_dir
            self._cupti = self._backend_spec.factory(**factory_kwargs)
            if (
                not graph_enabled or self._backend_spec.requires_eager
            ) and not isinstance(self._cupti, EagerTimelineBackend):
                raise TypeError(
                    f"Timeline backend {config.backend!r} must implement "
                    "EagerTimelineBackend (make_eager_observer and register_pending_eager) "
                    "to observe eager execution"
                )
            self._nodes = getattr(self._cupti, "nodes", None)
        self._replays: GraphReplayCollector | None = None
        self.current_step: ProfileStep | None = None
        self._window = ProfileWindow(
            start_step=config.start_step,
            num_steps=config.num_steps,
            repeatable=config.allow_repeatable_windows,
        )
        self._window_seq = 0
        self._active_window_suffix: str | None = None
        self.session = self._session("eager")
        self._eager_stack: ExitStack | None = None
        self._eager_report_pending = False
        self._torch_report: dict | None = None
        self._deferred_finish_error: BaseException | None = None
        self._finished = False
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
        has_factory_backend = (
            self._backend_spec is not None and self._backend_spec.factory is not None
        )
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
                if self.graph_enabled or has_factory_backend
                else self.config.backend
            ),
            max_metadata_bytes=self.config.max_metadata_bytes,
        )

    def _current_runtime_device(self) -> Any | None:
        if self._device_type == "npu":
            npu_mod = getattr(torch, "npu", None)
            if npu_mod is not None and npu_mod.is_available():
                idx = (
                    self._device_index
                    if self._device_index is not None
                    else npu_mod.current_device()
                )
                return f"npu:{idx}"
            return None
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            return torch.cuda.current_device()
        return None

    def _validated_hardware_for(self, device) -> HardwareProfile:
        dev_type, dev_idx = _parse_device(device)
        if dev_type == "cuda":
            if dev_idx is None:
                dev_idx = torch.cuda.current_device()
            key: Any = ("cuda", dev_idx)
        else:
            key = (dev_type, dev_idx if dev_idx is not None else 0)
        cached = self._validated_hardware.get(key)
        if cached is None:
            cached = (
                self.hardware.validate_cuda_device(key[1])
                if dev_type == "cuda"
                else self.hardware.validate_runtime_device(device)
            )
            self._validated_hardware[key] = cached
            self.hardware = cached
            if self._cupti is not None:
                if hasattr(self._cupti, "set_hardware"):
                    self._cupti.set_hardware(cached)
                elif hasattr(self._cupti, "hardware"):
                    self._cupti.hardware = cached
        return cached

    def needs_post_capture_calibration(self) -> bool:
        """Return True when the backend builds its graph map after capture."""
        return (
            self.graph_enabled
            and self._cupti is not None
            and hasattr(self._cupti, "calibrate_graph")
        )

    @staticmethod
    def env_needs_post_capture_calibration(
        device: Any, *, enforce_eager: bool = False
    ) -> bool:
        """Return True when any rank in the run calibrates graphs after capture.

        Non-profiled ranks (excluded by ``config.ranks``) must still mirror the
        lockstep eager + replay calls so multi-rank collectives never deadlock.
        """
        if enforce_eager:
            return False
        path = os.environ.get("TOKENSPEED_TIMELINE_CONFIG")
        if not path or not Path(path).is_file():
            return False
        dev_type, _ = _parse_device(device)
        try:
            data = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            return False
        backend = data.get("backend")
        return backend == "npu_aclprof" and dev_type == "npu"

    def calibrate_capture(
        self,
        *,
        graph_key,
        run_eager,
        replay_graph,
        synchronize,
    ) -> None:
        """Run one-shot post-capture calibration (e.g. NPU aclprof task_map)."""
        if not self.needs_post_capture_calibration():
            return
        capture = self._captures.get(graph_key)
        if capture is None:
            return
        with allow_host_sync("post-capture graph utilization calibration"):
            self._cupti.calibrate_graph(
                capture,
                run_eager=run_eager,
                replay_graph=replay_graph,
                synchronize=synchronize,
            )

    def on_capture_begin(self) -> None:
        """Arm capture-phase backend hooks (e.g. CUPTI GRAPHNODE_CLONED subscriber)."""
        if self._cupti is not None and hasattr(self._cupti, "on_capture_begin"):
            self._cupti.on_capture_begin()

    def on_capture_complete(self) -> None:
        """Release capture-phase hooks (e.g. cuptiUnsubscribe) after graph capture."""
        if self._cupti is not None and hasattr(self._cupti, "on_capture_complete"):
            self._cupti.on_capture_complete()

    def wait_export(self) -> dict | None:
        """Wait for any pending background async export to complete."""
        if self._cupti is not None and hasattr(self._cupti, "wait_export"):
            result = self._cupti.wait_export()
            if result is not None:
                self._cupti_summary = result
            return result
        return self._cupti_summary

    def _collector(self) -> GraphReplayCollector:
        if self._replays is None:
            self._replays = GraphReplayCollector(
                profile_config_sha256=self.profile_config_sha256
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
        draft_name = type(draft_model).__name__
        self.modules.append((draft_model, None, draft_name))
        self._module_model_names[id(draft_model)] = draft_name
        try:
            draft_layers = draft_model.get_submodule(layers_attr)
        except AttributeError:
            draft_layers = None
        if isinstance(draft_layers, torch.nn.ModuleList) and len(draft_layers):
            for idx, layer in enumerate(draft_layers):
                self.modules.append((layer, idx, f"draft.layers.{idx}"))
                self._module_model_names[id(layer)] = draft_name

    def _modules_with_model_names(
        self,
    ) -> list[tuple[Any, int | None, str, str | None]]:
        return [
            (mod, lid, name, self._module_model_names.get(id(mod)))
            for mod, lid, name in self.modules
        ]

    def _watch_modules(self, stack: ExitStack, session: ProfileSession) -> None:
        stack.enter_context(
            session.watch_module_hierarchy(self._modules_with_model_names())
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
        del disable_prefill_graph, speculative
        path = os.environ.get("TOKENSPEED_TIMELINE_CONFIG")
        if not path:
            return None
        dev_type, _ = _parse_device(device)
        if dev_type == "cuda" and torch.version.hip is not None:
            raise ValueError("Utilization timelines require NVIDIA CUDA")
        if not Path(path).is_file():
            if dev_type != "cuda":
                raise ValueError("Utilization timelines require NVIDIA CUDA")
        data = json.loads(Path(path).read_text())
        try:
            config = UtilizationProfileConfig(**data)
        except TypeError as exc:
            raise ValueError("Missing or unknown timeline config field") from exc
        spec = get_timeline_backend(config.backend)
        if spec is None or dev_type not in spec.supported_devices:
            if spec is not None and spec.supported_devices == ("cuda",):
                raise ValueError("Utilization timelines require NVIDIA CUDA")
            raise ValueError(
                f"Timeline backend {config.backend!r} does not support device {dev_type!r}"
            )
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
        if spec.requires_eager and not enforce_eager:
            raise ValueError(
                "Torch utilization timelines require --enforce-eager "
                "(Kineto does not expose per-node CUDA graph attribution)"
            )
        return cls(
            config,
            model=model,
            model_id=model_id,
            rank=rank,
            graph_enabled=not enforce_eager,
            mapping=mapping,
            device=device,
        )

    def start_window(self, *, window_id: str | None = None) -> None:
        self.wait_export()
        if self.hardware.schema_version in (2, 3):
            active_dev = self._current_runtime_device()
            if active_dev is not None:
                self._validated_hardware_for(active_dev)
        collector = self._collector()
        self._window.start()
        try:
            collector.reset_window()
            self._deferred_finish_error = None
            self._eager_report_pending = False
            self._finished = False
            self._window_seq += 1
            if window_id is not None:
                self._active_window_suffix = window_id
            elif self._window_seq > 1:
                self._active_window_suffix = f"w{self._window_seq}"
            else:
                self._active_window_suffix = None
            if self._window_seq > 1 and self.config.backend == "torch":
                suffix = self._active_window_suffix or f"w{self._window_seq}"
                self.session = self._session(f"eager:{suffix}")
                self._torch_report = None
            if self._cupti is not None:
                self._cupti.start()
            collector.emit(
                {
                    "event": "window_started",
                    "run_id": self.config.run_id,
                    "rank": self.rank,
                    "window_index": self._window_seq,
                    "window_suffix": self._active_window_suffix,
                    "start_step": self.config.start_step,
                    "num_steps": self.config.num_steps,
                }
            )
        except Exception:
            self._window.stop()
            if self._cupti is not None:
                self._cupti.abort()
            raise

    def abort_window(self) -> None:
        """Idempotently unwind a started profiling window without exporting reports."""
        self._window.stop()
        self._eager_report_pending = False
        if self._cupti is not None:
            self._cupti.abort()
        if self._eager_stack is not None:
            try:
                self._finish_eager(RuntimeError("profiling window aborted"))
            except Exception:
                pass

    def stop_window(self, *, suffix: str | None = None):
        self._window.stop()
        effective_suffix = suffix if suffix is not None else self._active_window_suffix
        self._active_window_suffix = effective_suffix
        try:
            self._finish_eager(None, suffix=effective_suffix)
        finally:
            if self._deferred_finish_error is not None:
                err, self._deferred_finish_error = self._deferred_finish_error, None
                if self._cupti is not None:
                    self._cupti.abort()
                raise err
        tag = (
            f"rank-{self.rank}.{effective_suffix}"
            if effective_suffix
            else f"rank-{self.rank}"
        )
        if self._cupti is not None:
            out_dir = Path(self.config.output_dir)
            backend_tag = self.config.backend
            trace_path = out_dir / f"{tag}.{backend_tag}.trace.json.gz"
            summary_path = out_dir / f"{tag}.{backend_tag}-utilization.json"
            with allow_host_sync(
                f"flush {backend_tag} activity and export Perfetto trace"
            ):
                self._cupti_summary = self._cupti.stop_and_export(
                    trace_path=trace_path,
                    summary_path=summary_path,
                    async_export=self.config.async_export,
                )
            self._cupti_trace_path = trace_path
        collector = self._collector()
        step_records = json.loads(
            json.dumps(collector.drain_records(), allow_nan=False)
        )
        report = {
            "schema": "tokenspeed.profile_window/v1",
            "run_id": self.config.run_id,
            "rank": self.rank,
            "start_step": self.config.start_step,
            "num_steps": self.config.num_steps,
            "observed_serving_steps": self._window.observed,
            **collector.flush_ready(),
            "records": step_records,
        }
        if effective_suffix is not None:
            report["window_suffix"] = effective_suffix
        if self._cupti_trace_path is not None:
            report["cupti_trace_path"] = str(self._cupti_trace_path)
        with (Path(self.config.output_dir) / f"{tag}.window.json").open("x") as stream:
            json.dump(report, stream, allow_nan=False)
        return report

    def begin_step(self, *, step, request_ids, pool_indices):
        if not self._window.select():
            return None
        cupti = self._cupti
        on_ready = (
            (
                lambda ready_step: (
                    cupti.finalize_replay_metadata(ready_step.step_id)
                    if ready_step.capture is not None
                    else None
                )
            )
            if cupti is not None and hasattr(cupti, "finalize_replay_metadata")
            else None
        )
        return ProfileStep(
            owner=self._collector(),
            run_id=self.config.run_id,
            rank=self.rank,
            serving_step=step,
            request_ids=tuple(request_ids),
            pool_indices=tuple(pool_indices),
            on_ready=on_ready,
        )

    @contextmanager
    def capture(self, *, graph_key, batch_size, query_width, storage_region=None):
        if not self.graph_enabled:
            yield
            return
        make_capture = getattr(self._cupti, "make_capture", None)
        if make_capture is None and self._nodes is None:
            yield
            return

        self._collector()
        active_dev = self._current_runtime_device()
        if active_dev is not None:
            hardware = self._validated_hardware_for(active_dev)
        elif self.device.type == "cuda":
            hardware = self._validated_hardware_for(torch.cuda.current_device())
        else:
            hardware = self.hardware
        self._capture_sequence += 1
        capture_id = f"{self.config.run_id}:r{self.rank}:c{self._capture_sequence}"
        capture_metadata = {
            **self.static_metadata,
            "run_id": self.config.run_id,
            "logical_batch": batch_size,
            "query_width": query_width,
        }
        if callable(make_capture):
            capture = make_capture(
                session=self._session(capture_id),
                costs=self.costs,
                hardware=hardware,
                capture_id=capture_id,
                graph_key=graph_key,
                max_metadata_bytes=self.config.max_metadata_bytes,
                max_scopes=self.config.max_scopes,
                metadata=capture_metadata,
                modules=self._modules_with_model_names(),
            )
        else:
            from tokenspeed_kernel.profile_cupti import GraphCapture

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
                    metadata=capture_metadata,
                    modules=self._modules_with_model_names(),
                )
        with capture:
            yield
        self._captures[graph_key] = capture

    def replay(
        self,
        *,
        graph_key,
        batch_size,
        padded_batch_size,
        query_width,
        query_shard,
        seq_lens=None,
        packed_query_capacity: int | None = None,
        live_query_tokens: int | None = None,
    ):
        if self.current_step is None or self._cupti is None:
            return nullcontext()
        geometry = {
            "batch_size": batch_size,
            "padded_batch_size": padded_batch_size,
            "query_width": query_width,
            "query_shard": query_shard is not None,
        }
        if packed_query_capacity is not None:
            geometry["packed_verify"] = True
            geometry["packed_query_capacity"] = packed_query_capacity
            geometry["live_query_tokens"] = live_query_tokens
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
            seq_lens=seq_lens,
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
        elif self._eager_report_pending:
            try:
                self._finish_eager(None, suffix=self._active_window_suffix)
            except Exception as exc:
                errors.append(exc)
        if self._cupti is not None:
            try:
                self.wait_export()
            except Exception as exc:
                errors.append(exc)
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
            if not isinstance(self._cupti, EagerTimelineBackend):
                step.unavailable(
                    f"timeline_backend_{self.config.backend}_lacks_eager_observer"
                )
                yield
                return
            active_dev = self._current_runtime_device()
            if active_dev is not None:
                self._validated_hardware_for(active_dev)
            session = self._session(f"eager:{step.serving_step}")
            observer = self._cupti.make_eager_observer(
                max_metadata_bytes=self.config.max_metadata_bytes
            )
            if not isinstance(observer, EagerProfileObserver):
                raise TypeError(
                    f"Timeline backend {self.config.backend!r} returned an eager observer "
                    "that does not implement EagerProfileObserver"
                )
            with ExitStack() as stack:
                if hasattr(self._cupti, "selected_step_scope"):
                    stack.enter_context(self._cupti.selected_step_scope())
                self._watch_modules(stack, session)
                stack.enter_context(session.observe(observer))
                with session.iteration(iter_id=step.serving_step, metadata=metadata):
                    yield
            if step.unavailable_reason is None:
                self._cupti.register_pending_eager(session, observer)
                step.bind_shared_eager(self.config.backend)
            else:
                observer.discard()
            return
        if not self.graph_enabled:
            with self.session.batch_metadata(metadata):
                yield
            return
        yield

    def _start_eager(self):
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            self._validated_hardware_for(torch.cuda.current_device())
        with ExitStack() as stack:
            self._watch_modules(stack, self.session)
            self._eager_stack = stack.pop_all()
        self._eager_report_pending = True

    def _detach_eager_hooks(self, error: BaseException | None) -> bool:
        stack, self._eager_stack = self._eager_stack, None
        if stack is None:
            return False
        self._finished = True
        self._close_stack(stack, error)
        return True

    def _finish_eager(self, error: BaseException | None, *, suffix: str | None = None):
        detached = self._detach_eager_hooks(error)
        pending = self._eager_report_pending
        self._eager_report_pending = False
        if not detached and not pending:
            return
        if error is None and (self.session.ops or self.session.layers):
            with allow_host_sync(
                "resolve deferred torch utilization metadata after profiling"
            ):
                self._torch_report = self.session.report(costs=self.costs)
            metrics_path = (
                Path(self.config.output_dir) / f"rank-{self.rank}.{suffix}.metrics.json"
                if suffix
                else self.output
            )
            with metrics_path.open("x") as stream_out:
                json.dump(self._torch_report, stream_out, allow_nan=False)

    def annotate_torch_trace_file(
        self, trace_path: str | Path, *, suffix: str | None = None
    ) -> Path | None:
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
        effective_suffix = suffix if suffix is not None else self._active_window_suffix
        tag = (
            f"rank-{self.rank}.{effective_suffix}"
            if effective_suffix
            else f"rank-{self.rank}"
        )
        summary_path = Path(self.config.output_dir) / f"{tag}.torch-utilization.json"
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
            if (
                identity is None
                or self.graph_enabled
                or self._cupti is not None
                or self._finished
            ):
                if (
                    identity is not None
                    and self._cupti is not None
                    and not self._finished
                    and hasattr(self._cupti, "selected_step_scope")
                ):
                    with self._cupti.selected_step_scope():
                        yield
                    return
                yield
                return
            if self._eager_stack is None:
                self._start_eager()
            with self.session.iteration(iter_id=step, metadata=self.static_metadata):
                yield
            if identity.unavailable_reason is None:
                identity.bind_shared_eager(self.config.backend)
            if self._window.selected >= self.config.num_steps:
                # Detach module hooks at the selection boundary and defer
                # metadata synchronization/report export to stop_window().
                self._detach_eager_hooks(None)
        except BaseException as error:
            if self._eager_stack is not None:
                try:
                    self._finish_eager(error)
                except OSError as exc:
                    self._deferred_finish_error = exc
            raise
        finally:
            self.current_step = previous
