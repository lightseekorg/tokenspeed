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

import hashlib
import json
import os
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
    capture_graph_integer_snapshots: bool = False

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
            or self.hbm_policy not in {"logical_io_once", "unavailable"}
        ):
            raise ValueError("Explicit run_id and HBM policy required")
        if not isinstance(self.capture_graph_integer_snapshots, bool):
            raise ValueError("capture_graph_integer_snapshots must be a boolean")
        spec = get_timeline_backend(self.backend)
        if spec is None or spec.factory is None:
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


_AUTO_LAYER_PATHS = (
    "model.layers",
    "layers",
    "transformer.h",
    "language_model.model.layers",
)


def _resolve_layers_module(
    model: torch.nn.Module, layers_path: str
) -> tuple[str, torch.nn.ModuleList]:
    if layers_path != "auto":
        layers = model.get_submodule(layers_path)
        if not isinstance(layers, torch.nn.ModuleList) or not len(layers):
            raise ValueError("layers must name a nonempty ModuleList of decoder layers")
        return layers_path, layers
    for candidate in _AUTO_LAYER_PATHS:
        try:
            layers = model.get_submodule(candidate)
        except AttributeError:
            continue
        if isinstance(layers, torch.nn.ModuleList) and len(layers):
            return candidate, layers
    raise ValueError(
        "Could not auto-detect a nonempty decoder layers ModuleList on model "
        f"(checked {', '.join(_AUTO_LAYER_PATHS)})"
    )


def _select_backend_for_device(dev_type: str) -> str:
    if dev_type == "cuda":
        return "cupti"
    matches = [
        name
        for name in list_timeline_backends()
        if (spec := get_timeline_backend(name)) is not None
        and spec.factory is not None
        and dev_type in spec.supported_devices
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(f"No timeline backend is registered for device {dev_type!r}")
    raise ValueError(
        f"Multiple timeline backends support device {dev_type!r}: {matches}"
    )


def _write_json_atomic(path: Path, data: Any, *, exclusive: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive and path.exists():
        raise FileExistsError(f"Refusing to overwrite existing profile file: {path}")
    fd, tmp_str = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_str)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, allow_nan=False)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class RuntimeUtilizationProfile:
    """One configured rank; observes eager and CUDA Graph execution without changing results."""

    def __init__(
        self,
        config: UtilizationProfileConfig,
        *,
        model,
        model_id: str,
        rank: int,
        graph_enabled: bool = False,
        mapping=None,
        hardware_profile: HardwareProfile | None = None,
    ):
        self.config, self.model, self.model_id, self.rank = (
            config,
            model,
            model_id,
            rank,
        )
        self.graph_enabled = graph_enabled
        self.hardware = (
            hardware_profile
            if hardware_profile is not None
            else HardwareProfile.from_file(config.hardware)
        )
        self._active_output_dir: Path | None = (
            Path(config.output_dir) if config.output_dir else None
        )
        self._active_run_id: str = config.run_id
        self.costs = default_cost_registry(hbm_policy=config.hbm_policy)
        layers_name, layers = _resolve_layers_module(model, config.layers)
        self._layers_path = layers_name
        target_name = type(model).__name__
        self.modules = [
            (model, None, target_name),
            *((layer, idx, f"{layers_name}.{idx}") for idx, layer in enumerate(layers)),
        ]
        self._module_model_names: dict[int, str] = {
            id(model): target_name,
            **{id(layer): target_name for layer in layers},
        }
        self._attached_draft_ids: set[int] = set()
        self._validated_hardware: dict[tuple[str, int], HardwareProfile] = {}
        payload = asdict(config)
        contents = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        self.profile_config_sha256 = hashlib.sha256(contents.encode()).hexdigest()
        self._config_payload = payload
        self._config_contents = contents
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
        self._backend_spec = get_timeline_backend(config.backend)
        assert self._backend_spec is not None and self._backend_spec.factory is not None
        self._cupti: Any = self._backend_spec.factory(
            run_id=config.run_id,
            rank=rank,
            hardware=self.hardware,
            costs=self.costs,
            max_metadata_bytes=config.max_metadata_bytes,
            metadata_slots=config.metadata_slots,
        )
        if not graph_enabled and not isinstance(self._cupti, EagerTimelineBackend):
            raise TypeError(
                f"Timeline backend {config.backend!r} must implement "
                "EagerTimelineBackend (make_eager_observer and register_pending_eager) "
                "to observe eager execution"
            )
        self._nodes: Any | None = getattr(self._cupti, "nodes", None)
        self._cupti_summary: dict | None = None
        self._cupti_trace_path: Path | None = None
        self._replays: GraphReplayCollector | None = None
        self.current_step: ProfileStep | None = None
        self._window = ProfileWindow(
            start_step=config.start_step,
            num_steps=config.num_steps,
            repeatable=config.allow_repeatable_windows,
        )
        self._window_seq = 0
        self._active_window_suffix: str | None = None
        if config.output_dir:
            self._write_config_file(
                Path(config.output_dir) / f"rank-{rank}.config.json",
                run_id=config.run_id,
            )

    def _write_config_file(self, path: Path, *, run_id: str) -> None:
        _write_json_atomic(
            path,
            {
                "schema": "tokenspeed.profile_config/v1",
                "run_id": run_id,
                "rank": self.rank,
                "config": self._config_payload,
                "contents": self._config_contents,
                "sha256": self.profile_config_sha256,
                "hardware": asdict(self.hardware),
                "graph_enabled": self.graph_enabled,
                "static_metadata": self.static_metadata,
            },
            exclusive=True,
        )

    def _session(self, suffix: str) -> ProfileSession:
        run_id = self._active_run_id
        return ProfileSession(
            run_id=run_id if suffix == "eager" else f"{run_id}:{suffix}",
            model_id=self.model_id,
            rank=self.rank,
            backend="none",
            max_metadata_bytes=self.config.max_metadata_bytes,
        )

    def _validated_hardware_for(self, device) -> HardwareProfile:
        dev_obj = torch.device(device) if not isinstance(device, int) else None
        dev_type = dev_obj.type if dev_obj is not None else "cuda"
        if dev_type == "cuda":
            dev_idx = (
                dev_obj.index
                if dev_obj is not None and dev_obj.index is not None
                else (
                    device if isinstance(device, int) else torch.cuda.current_device()
                )
            )
            key = ("cuda", dev_idx)
        else:
            key = (dev_type, dev_obj.index or 0 if dev_obj is not None else 0)
        cached = self._validated_hardware.get(key)
        if cached is None:
            cached = (
                self.hardware.validate_cuda_device(key[1])
                if dev_type == "cuda"
                else self.hardware.validate_runtime_device(device)
            )
            self._validated_hardware[key] = cached
            self.hardware = cached
            set_hw = getattr(self._cupti, "set_hardware", None)
            if set_hw is not None:
                set_hw(cached)
        return cached

    def on_capture_begin(self) -> None:
        """Arm capture-phase backend hooks (e.g. CUPTI GRAPHNODE_CLONED subscriber)."""
        self._cupti.on_capture_begin()

    def on_capture_complete(self) -> None:
        """Release capture-phase hooks (e.g. cuptiUnsubscribe) after graph capture."""
        self._cupti.on_capture_complete()

    def wait_export(self) -> dict | None:
        """Wait for any pending background async export to complete."""
        result = self._cupti.wait_export()
        if result is not None:
            self._cupti_summary = result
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

    @classmethod
    def from_cli(
        cls,
        *,
        model,
        model_id: str,
        rank: int,
        device,
        enforce_eager: bool,
        hardware: str | None = None,
        ranks: list[int] | None = None,
        capture_graph_integer_snapshots: bool = False,
        mapping=None,
    ):
        """Construct a utilization profile from --enable-utilization-profiler CLI args.

        Uses one unified TimelineBackend path (CUPTI on CUDA) for both CUDA Graph and
        eager execution, with zero in-graph observer nodes by default.
        """
        dev_type = torch.device(device).type
        if dev_type == "cuda" and torch.version.hip is not None:
            raise ValueError("Utilization timelines require NVIDIA CUDA")
        backend = _select_backend_for_device(dev_type)
        if hardware is not None:
            hw_profile = HardwareProfile.from_file(hardware)
            hw_path = str(Path(hardware).resolve())
        else:
            hw_profile, resolved_path = HardwareProfile.auto_discover(device=device)
            hw_path = str(resolved_path)
        selected_ranks = [0] if ranks is None else list(ranks)
        config = UtilizationProfileConfig(
            run_id="utilization",
            output_dir="",
            hardware=hw_path,
            layers="auto",
            start_step=1,
            num_steps=1,
            max_scopes=8192,
            hbm_policy="logical_io_once",
            backend=backend,
            ranks=selected_ranks,
            async_export=True,
            allow_repeatable_windows=True,
            capture_graph_integer_snapshots=capture_graph_integer_snapshots,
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
        if rank not in selected_ranks:
            return None
        return cls(
            config,
            model=model,
            model_id=model_id,
            rank=rank,
            graph_enabled=not enforce_eager,
            mapping=mapping,
            hardware_profile=hw_profile,
        )

    def start_window(
        self,
        *,
        window_id: str | None = None,
        output_dir: str | None = None,
        run_id: str | None = None,
        start_step: int | None = None,
        num_steps: int | None = None,
        unbounded: bool = False,
    ) -> None:
        self.wait_export()
        effective_out_dir = (
            Path(output_dir)
            if output_dir
            else (Path(self.config.output_dir) if self.config.output_dir else None)
        )
        if effective_out_dir is None:
            raise ValueError("Utilization window requires an output_dir")
        if (
            self.hardware.is_structured
            and torch.cuda.is_available()
            and torch.cuda.is_initialized()
        ):
            self._validated_hardware_for(torch.cuda.current_device())
        collector = self._collector()
        self._window.start(
            start_step=start_step, num_steps=num_steps, unbounded=unbounded
        )
        try:
            collector.reset_window()
            self._window_seq += 1
            if window_id is not None:
                self._active_window_suffix = window_id
            elif self._window_seq > 1:
                self._active_window_suffix = f"w{self._window_seq}"
            else:
                self._active_window_suffix = None
            self._active_output_dir = effective_out_dir
            self._active_run_id = run_id or window_id or self.config.run_id
            if hasattr(self._cupti, "run_id"):
                self._cupti.run_id = self._active_run_id
            if not self.config.output_dir or (
                output_dir and Path(output_dir) != Path(self.config.output_dir)
            ):
                tag = (
                    f"rank-{self.rank}.{self._active_window_suffix}"
                    if self._active_window_suffix
                    else f"rank-{self.rank}"
                )
                self._write_config_file(
                    effective_out_dir / f"{tag}.config.json",
                    run_id=self._active_run_id,
                )
            self._cupti.start()
            collector.emit(
                {
                    "event": "window_started",
                    "run_id": self._active_run_id,
                    "rank": self.rank,
                    "window_index": self._window_seq,
                    "window_suffix": self._active_window_suffix,
                    "start_step": self._window.effective_start_step,
                    "num_steps": self._window.effective_num_steps,
                }
            )
        except Exception:
            self._window.stop()
            self._cupti.abort()
            raise

    def abort_window(self) -> None:
        """Idempotently unwind a started profiling window without exporting reports."""
        self._window.stop()
        self._cupti.abort()

    def stop_window(self, *, suffix: str | None = None):
        self._window.stop()
        effective_suffix = suffix if suffix is not None else self._active_window_suffix
        self._active_window_suffix = effective_suffix
        tag = (
            f"rank-{self.rank}.{effective_suffix}"
            if effective_suffix
            else f"rank-{self.rank}"
        )
        out_dir = self._active_output_dir or Path(self.config.output_dir)
        trace_path = out_dir / f"{tag}.cupti.trace.json.gz"
        summary_path = out_dir / f"{tag}.cupti-utilization.json"
        with allow_host_sync("flush CUPTI activity and export Perfetto trace"):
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
            "run_id": self._active_run_id,
            "rank": self.rank,
            "start_step": self._window.effective_start_step,
            "num_steps": self._window.effective_num_steps,
            "observed_serving_steps": self._window.observed,
            **collector.flush_ready(),
            "records": step_records,
            "cupti_trace_path": str(trace_path),
        }
        if effective_suffix is not None:
            report["window_suffix"] = effective_suffix
        _write_json_atomic(out_dir / f"{tag}.window.json", report, exclusive=True)
        return report

    def begin_step(self, *, step, request_ids, pool_indices):
        if not self._window.select():
            return None
        finalize = getattr(self._cupti, "finalize_replay_metadata", None)
        on_ready = (
            (
                lambda ready_step: (
                    finalize(ready_step.step_id)
                    if ready_step.capture is not None
                    else None
                )
            )
            if finalize is not None
            else None
        )
        return ProfileStep(
            owner=self._collector(),
            run_id=self._active_run_id,
            rank=self.rank,
            serving_step=step,
            request_ids=tuple(request_ids),
            pool_indices=tuple(pool_indices),
            on_ready=on_ready,
        )

    @contextmanager
    def capture(self, *, graph_key, batch_size, query_width, storage_region=None):
        if not self.graph_enabled or self._nodes is None:
            yield
            return
        from tokenspeed_kernel.profile_cupti import GraphCapture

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
                modules=self._modules_with_model_names(),
                capture_integer_snapshots=self.config.capture_graph_integer_snapshots,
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
        if self.current_step is None:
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

    @contextmanager
    def eager(self, *, batch_size, input_tokens, decode_query_width, query_sharded):
        step = self.current_step
        if step is None:
            yield
            return
        if not isinstance(self._cupti, EagerTimelineBackend):
            step.unavailable(
                f"timeline_backend_{self.config.backend}_lacks_eager_observer"
            )
            yield
            return
        metadata = {
            **self.static_metadata,
            "logical_batch": batch_size,
            "logical_tokens": input_tokens,
        }
        if batch_size == 1:
            metadata["query_width"] = input_tokens
        elif (
            not query_sharded
            and decode_query_width is not None
            and input_tokens == batch_size * decode_query_width
        ):
            metadata["query_width"] = decode_query_width
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            self._validated_hardware_for(torch.cuda.current_device())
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
            selected_scope = getattr(self._cupti, "selected_step_scope", None)
            if selected_scope is not None:
                stack.enter_context(selected_scope())
            stack.enter_context(
                session.watch_module_hierarchy(self._modules_with_model_names())
            )
            stack.enter_context(session.observe(observer))
            with session.iteration(iter_id=step.serving_step, metadata=metadata):
                yield
        if step.unavailable_reason is None:
            self._cupti.register_pending_eager(session, observer)
            step.bind_shared_eager(self.config.backend)
        else:
            observer.discard()

    @contextmanager
    def iteration(self, *, step: int, identity: ProfileStep | None = None):
        del step
        previous, self.current_step = self.current_step, identity
        try:
            selected_scope = (
                getattr(self._cupti, "selected_step_scope", None)
                if identity is not None
                else None
            )
            with selected_scope() if selected_scope is not None else nullcontext():
                yield
        finally:
            self.current_step = previous

    def release_graphs(self):
        self._captures.clear()

    def close(self) -> None:
        """Drain pending export work and release collector and capture resources."""
        errors: list[Exception] = []
        self._window.stop()
        for fn in (self.wait_export, self._cupti.abort):
            try:
                fn()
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
