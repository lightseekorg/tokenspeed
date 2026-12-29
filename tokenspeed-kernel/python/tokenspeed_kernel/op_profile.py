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

"""Host metadata collection and offline costs for registered ops and layers."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from functools import partial, wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol
from urllib.parse import quote

import torch

if TYPE_CHECKING:
    from tokenspeed_kernel.profile_costs import CollectiveTraffic
    from tokenspeed_kernel.registry import KernelSpec

PROFILE_METADATA_COPY_LABEL = "Profiler integer metadata D2H"
_SCALAR_TYPES = (type(None), bool, int, float, str)


def is_profile_observer_hook(fn: Any) -> bool:
    """Return True if ``fn`` is a read-only forward hook installed by ``watch_module``."""
    return getattr(fn, "_tokenspeed_profile_observer", False) is True


@dataclass
class _IntegerSnapshot:
    target: dict[str, tuple[int, ...] | None]
    name: str
    host: torch.Tensor

    def resolve(self) -> None:
        self.target[self.name] = tuple(self.host.tolist())


class ProfileObserver(Protocol):
    def record_func(
        self, label: str, *, display_name: str
    ) -> AbstractContextManager: ...
    def snapshot_integer_values(
        self, source: torch.Tensor, target: dict, name: str
    ) -> None: ...
    def snapshot_integer_selection(
        self, producer: Callable, target: dict, inputs: dict, name: str
    ) -> None: ...


@dataclass(frozen=True)
class TensorDescription:
    shape: tuple[int, ...]
    dtype: str
    stride: tuple[int, ...]
    device: str
    logical_bytes: int
    storage_offset: int | None = None
    pointer_mod256: int | None = None


def _describe(
    value: Any, path: str, result: dict[str, TensorDescription], storage=None
) -> None:
    if isinstance(value, torch.Tensor):
        if storage is not None and value.numel():
            storage[path] = (value.device, value.untyped_storage().data_ptr())
        result[path] = TensorDescription(
            tuple(value.shape),
            str(value.dtype),
            tuple(value.stride()),
            str(value.device),
            value.numel() * value.element_size(),
            value.storage_offset(),
            value.data_ptr() % 256,
        )
    elif isinstance(value, (tuple, list)):
        for idx, item in enumerate(value):
            _describe(item, f"{path}[{idx}]", result, storage)
    elif isinstance(value, dict):
        for key, item in value.items():
            _describe(item, f"{path}[{key!r}]", result)
    elif is_dataclass(value) and not isinstance(value, type):
        for item in fields(value):
            _describe(getattr(value, item.name), f"{path}.{item.name}", result)


def _snapshot_selection(
    observer: ProfileObserver | ProfileSession, producer, target, inputs, name
):
    scope_fn = getattr(observer, "observer_scope", None)
    with scope_fn() if scope_fn is not None else nullcontext():
        source = producer()
        if (
            source.dtype not in (torch.int32, torch.int64)
            or not source.is_contiguous()
            or not 0 < source.numel() <= 4096
        ):
            raise ValueError("Integer selection must be bounded and contiguous")
        _describe(source, name, inputs)
        observer.snapshot_integer_values(source.view(-1), target, name)


def _record_torch_execution_context(arguments: dict[str, Any], metadata: dict) -> None:
    """Read host-owned math settings during profiling; never query a device."""
    cuda_backends = getattr(torch.backends, "cuda", None)
    matmul = getattr(cuda_backends, "matmul", None)
    for name in (
        "allow_tf32",
        "allow_fp16_reduced_precision_reduction",
        "allow_bf16_reduced_precision_reduction",
        "allow_fp16_accumulation",
    ):
        metadata[f"torch_matmul_{name}"] = getattr(matmul, name, None)
    pref_blas_fn = getattr(cuda_backends, "preferred_blas_library", None)
    metadata.update(
        torch_version=str(torch.__version__),
        torch_cuda_version=torch.version.cuda,
        torch_git_version=torch.version.git_version,
        torch_float32_matmul_precision=torch.get_float32_matmul_precision(),
        torch_preferred_blas_library=(
            str(pref_blas_fn()) if callable(pref_blas_fn) else None
        ),
        profile_argument_names=tuple(arguments),
        profile_none_arguments=tuple(k for k, v in arguments.items() if v is None),
        profile_tensor_arguments=tuple(
            k for k, v in arguments.items() if isinstance(v, torch.Tensor)
        ),
    )
    for name, value in arguments.items():
        if type(value) in (bool, int, float, str) or isinstance(value, torch.dtype):
            metadata[f"profile_argument_{name}"] = (
                str(value) if isinstance(value, torch.dtype) else value
            )


@dataclass(frozen=True)
class OpProfile:
    """Opt in a function for host metadata collection and offline cost analysis."""

    cost_rule: str | None
    scalar_args: tuple[str, ...] = ()
    integer_tensor_args: tuple[str, ...] = ()
    tensor_args: tuple[str, ...] = ()
    metadata_preparer: Callable[[dict[str, Any]], None] | None = None
    integer_tensor_max_elements: int = 4096

    def __post_init__(self):
        if (
            type(self.integer_tensor_max_elements) is not int
            or self.integer_tensor_max_elements < 1
        ):
            raise ValueError("integer_tensor_max_elements must be a positive integer")


@dataclass(frozen=True)
class OpRecord:
    iter_id: int
    layer_id: int | None
    occurrence: int | None
    inner_id: int
    op_name: str
    implementation: str
    cost_rule: str | None
    inputs: dict[str, TensorDescription]
    outputs: dict[str, TensorDescription]
    cpu_start_ns: int
    cpu_duration_ns: int
    error: str | None
    trace_label: str
    autocast_enabled: bool = False
    scalar_args: dict[str, Any] = field(default_factory=dict)
    tensor_values: dict[str, tuple[int, ...] | None] = field(default_factory=dict)
    static_traits: dict[str, Any] = field(default_factory=dict)
    module_path: str | None = None
    module_type: str | None = None


@dataclass(frozen=True)
class LayerRecord:
    iter_id: int
    layer_id: int | None
    occurrence: int
    cpu_start_ns: int
    cpu_duration_ns: int
    error: str | None
    trace_label: str
    model_name: str | None = None


@dataclass(frozen=True)
class _Context:
    session: ProfileSession
    iter_id: int
    layer_id: int | None
    occurrence: int | None
    metadata: dict[str, Any] | None = None
    model_name: str | None = None


_current: ContextVar[_Context | None] = ContextVar("op_profile_context", default=None)
_recording_inputs: ContextVar[dict | None] = ContextVar("profile_inputs", default=None)
_recording_values: ContextVar[dict | None] = ContextVar("profile_values", default=None)
_recording_op: ContextVar[dict[str, Any] | None] = ContextVar(
    "op_profile_recording_op", default=None
)
_module_stack: ContextVar[tuple[tuple[str, str], ...]] = ContextVar(
    "op_profile_module_stack", default=()
)


def current_op_metadata() -> dict[str, Any] | None:
    return _recording_op.get()


def profile_session_active() -> bool:
    return _current.get() is not None


@contextmanager
def observer_scope() -> Iterator[None]:
    """Tag profiler-owned helper GPU work so it is excluded from model timing."""
    ctx = _current.get()
    if ctx is None:
        yield
        return
    with ctx.session.observer_scope():
        yield


def _unwrap_partial(implementation: Callable) -> Callable:
    while isinstance(implementation, partial):
        implementation = implementation.func
    return implementation


@dataclass(frozen=True)
class _ImplementationEngineContract:
    implementation: Callable
    compute_type: str
    contract_id: str


_ENGINE_CONTRACT_SUFFIXES = ("_simt", "_tensor", "_cube", "_vector", "_mxu")


def profile_engine_contract(*, compute_type: str, contract_id: str) -> Callable:
    """Declare an implementation-owned compute contract without wrapping it."""
    if (
        not isinstance(compute_type, str)
        or not compute_type.endswith(_ENGINE_CONTRACT_SUFFIXES)
        or not isinstance(contract_id, str)
        or not contract_id
    ):
        raise ValueError("Invalid implementation engine contract")

    def declare(implementation: Callable) -> Callable:
        implementation._tokenspeed_profile_engine_contract = (
            _ImplementationEngineContract(implementation, compute_type, contract_id)
        )
        return implementation

    return declare


def _implementation_engine_contract(implementation: Callable) -> tuple[str, str] | None:
    contract = getattr(implementation, "_tokenspeed_profile_engine_contract", None)
    if (
        not isinstance(contract, _ImplementationEngineContract)
        or contract.implementation is not implementation
        or not isinstance(contract.compute_type, str)
        or not contract.compute_type.endswith(_ENGINE_CONTRACT_SUFFIXES)
        or not isinstance(contract.contract_id, str)
        or not contract.contract_id
    ):
        return None
    return contract.compute_type, contract.contract_id


def record_selected_kernel(
    name: str,
    solution: str,
    *,
    implementation: Callable,
    default_contract: tuple[str, str] | None = None,
) -> None:
    """Attach the actual leaf and its implementation-owned proof to this op."""
    metadata = current_op_metadata()
    if metadata is None:
        return
    if (
        not isinstance(name, str)
        or not name
        or not isinstance(solution, str)
        or not solution
    ):
        raise ValueError("Selected kernel identity requires name and solution")
    contract = _implementation_engine_contract(implementation) or default_contract
    compute_type, engine_contract_id = (
        contract if contract is not None else (None, None)
    )
    for key, value in (
        ("selected_kernel_names", name),
        ("selected_solutions", solution),
        ("selected_compute_types", compute_type),
        ("selected_engine_contract_ids", engine_contract_id),
    ):
        metadata[key] = (*metadata.get(key, ()), value)
    single = len(metadata["selected_kernel_names"]) == 1
    metadata.update(
        selected_kernel_name=name if single else None,
        selected_solution=solution if single else None,
        selected_compute_type=compute_type if single else None,
        selected_engine_contract_id=engine_contract_id if single else None,
    )


class ProfileSession:
    """Collect host metadata within explicit, synchronous iteration windows."""

    def __init__(
        self,
        *,
        run_id: str,
        model_id: str,
        rank: int,
        backend: str,
        max_metadata_bytes: int | None = None,
    ) -> None:
        if backend not in {"none", "torch"}:
            raise ValueError(f"Unsupported recording backend: {backend}")
        if max_metadata_bytes is not None and (
            type(max_metadata_bytes) is not int or max_metadata_bytes < 1
        ):
            raise ValueError("max_metadata_bytes must be a positive integer")
        self.backend, self.run_id, self.model_id, self.rank = (
            backend,
            run_id,
            model_id,
            rank,
        )
        self.max_metadata_bytes = max_metadata_bytes
        self.ops: list[OpRecord] = []
        self.layers: list[LayerRecord] = []
        self._identities: dict[int, tuple[object, int | None, str | None]] = {}
        self._iterations: set[int] = set()
        self._active = False
        self._counts: dict[tuple[int, int | None], int] = {}
        self._occurrences: dict[tuple[int, int | None], int] = {}
        self._timeline: ProfileObserver | None = None
        self._pending: list[_IntegerSnapshot] = []
        self._pending_metadata_bytes = 0
        self._unavailable_snapshots: list[tuple[int, str, str]] = []
        self._copy_streams: set[torch.cuda.Stream] = set()

    @staticmethod
    def current() -> ProfileSession | None:
        ctx = _current.get()
        return ctx.session if ctx is not None else None

    def record_func(self, label: str, *, display_name: str | None = None):
        if self._timeline is not None:
            return self._timeline.record_func(
                label, display_name=label if display_name is None else display_name
            )
        if self.backend == "torch":
            return torch.profiler.record_function(label)
        return nullcontext()

    @contextmanager
    def observer_scope(self) -> Iterator[None]:
        if self._timeline is not None and hasattr(self._timeline, "observer_scope"):
            with self._timeline.observer_scope():
                yield
            return
        if self.backend == "torch":
            with torch.profiler.record_function(PROFILE_METADATA_COPY_LABEL):
                yield
            return
        yield

    def trace_label(
        self,
        *,
        level: str,
        name: str,
        iter_id: int,
        layer_id: int | None,
        occurrence: int | None,
        inner_id: int | None,
    ) -> str:
        identity = "ts.profile/" + "/".join(
            quote(str(v), safe="")
            for v in (
                self.run_id,
                self.model_id,
                self.rank,
                level,
                iter_id,
                layer_id,
                occurrence,
                inner_id,
            )
        )
        readable = quote(name, safe="._")
        scope = f"layer={layer_id} | {'op=' if level == 'op' else ''}{readable}"
        call = inner_id if level == "op" else occurrence
        return f"{scope} | rank={self.rank} iter={iter_id} call={call} | {identity}"

    def bind_layer(
        self, instance: object, *, layer_id: int | None, model_name: str | None = None
    ) -> None:
        if self._active:
            raise RuntimeError("Bind layer identities before recording")
        if layer_id is not None and layer_id < 0:
            raise ValueError("layer_id must be nonnegative")
        self._identities[id(instance)] = (instance, layer_id, model_name)

    def is_bound(self, instance: object) -> bool:
        return id(instance) in self._identities

    @contextmanager
    def observe(self, observer: ProfileObserver) -> Iterator[None]:
        if self._timeline is not None or self._active:
            raise RuntimeError(
                "Nested observers or attachment during an iteration are unsupported"
            )
        self._timeline = observer
        try:
            yield
        finally:
            if self._active:
                raise RuntimeError("Exit iteration before detaching its observer")
            self._timeline = None

    def observed_by(self, observer: ProfileObserver) -> bool:
        return self._timeline is observer

    def snapshot_integer_values(
        self, source: torch.Tensor, target: dict, name: str
    ) -> None:
        if self._timeline is not None:
            self._timeline.snapshot_integer_values(source, target, name)
        elif source.device.type == "cpu":
            target[name] = tuple(source.tolist())
        elif self.backend == "torch" and source.device.type in ("cuda", "npu"):
            nbytes = source.numel() * source.element_size()
            if (
                self.max_metadata_bytes is not None
                and self._pending_metadata_bytes + nbytes > self.max_metadata_bytes
            ):
                target[name] = None
                self._unavailable_snapshots.append(
                    (id(target), name, "torch_metadata_byte_capacity")
                )
                return
            dev_mod = (
                torch.npu
                if source.device.type == "npu" and hasattr(torch, "npu")
                else torch.cuda
            )
            stream = dev_mod.current_stream(source.device)
            with torch.profiler.record_function(PROFILE_METADATA_COPY_LABEL):
                host = torch.empty_like(source, device="cpu", pin_memory=True)
                host.copy_(source, non_blocking=True)
                source.record_stream(stream)
            self._pending_metadata_bytes += nbytes
            self._pending.append(_IntegerSnapshot(target, name, host))
            self._copy_streams.add(stream)

    @contextmanager
    def batch_metadata(self, metadata: dict[str, Any]) -> Iterator[None]:
        ctx = _current.get()
        if ctx is None or ctx.session is not self:
            raise RuntimeError("Batch metadata requires an active iteration")
        token = _current.set(replace(ctx, metadata=metadata))
        try:
            yield
        finally:
            _current.reset(token)

    @contextmanager
    def layer(
        self,
        instance: object,
        *,
        name: str,
        display_name: str,
        model_name: str | None = None,
    ) -> Iterator[None]:
        ctx = _current.get()
        if ctx is None or ctx.session is not self:
            yield
            return
        identity = self._identities.get(id(instance))
        if identity is None:
            raise ValueError("Bind the layer instance before recording")
        layer_id = identity[1]
        bound_model_name = identity[2]
        resolved_model_name = (
            model_name
            if model_name is not None
            else (
                bound_model_name
                if bound_model_name is not None
                else (
                    ctx.model_name
                    if ctx.model_name is not None
                    else (type(instance).__name__ if layer_id is None else None)
                )
            )
        )
        key = (ctx.iter_id, layer_id)
        occ = self._occurrences.get(key, 0)
        self._occurrences[key] = occ + 1
        token = _current.set(
            _Context(
                self, ctx.iter_id, layer_id, occ, ctx.metadata, resolved_model_name
            )
        )
        mod_stack_token = _module_stack.set(())
        label = self.trace_label(
            level="layer",
            name=name,
            iter_id=ctx.iter_id,
            layer_id=layer_id,
            occurrence=occ,
            inner_id=None,
        )
        start, error = time.perf_counter_ns(), None
        try:
            with self.record_func(label, display_name=display_name):
                yield
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            _module_stack.reset(mod_stack_token)
            _current.reset(token)
            self.layers.append(
                LayerRecord(
                    ctx.iter_id,
                    layer_id,
                    occ,
                    start,
                    time.perf_counter_ns() - start,
                    error,
                    label,
                    resolved_model_name,
                )
            )

    @contextmanager
    def watch_module(
        self,
        module: torch.nn.Module,
        *,
        layer_id: int | None,
        name: str,
        model_name: str | None = None,
    ) -> Iterator[None]:
        self.bind_layer(module, layer_id=layer_id, model_name=model_name)
        if getattr(module.forward, "_tokenspeed_profiled_layer", False):
            yield
            return
        stack: list = []

        def before(instance, args):
            ctx = _current.get()
            if ctx is not None and ctx.session is self:
                scope = self.layer(
                    instance, name=name, display_name=name, model_name=model_name
                )
                scope.__enter__()
                stack.append(scope)

        def after(instance, args, output):
            if stack:
                stack.pop().__exit__(*sys.exc_info())

        before._tokenspeed_profile_observer = True
        after._tokenspeed_profile_observer = True

        first = module.register_forward_pre_hook(before)
        try:
            last = module.register_forward_hook(after, always_call=True)
            try:
                yield
            finally:
                last.remove()
        finally:
            first.remove()
            if stack:
                err = sys.exc_info()
                while stack:
                    stack.pop().__exit__(*err)
                if err[0] is None:
                    raise RuntimeError("Unclosed module profiling scopes")

    @contextmanager
    def watch_module_hierarchy(
        self,
        modules: Sequence[tuple[Any, ...]],
        *,
        max_depth: int = 3,
        max_list_len: int = 8,
    ) -> Iterator[None]:
        """Watch target model/layer roots plus lightweight submodule path hooks."""
        watched_ids = {id(entry[0]) for entry in modules}
        skip_containers: set[int] = set()
        for entry in modules:
            mod = entry[0]
            if not isinstance(mod, torch.nn.Module):
                continue
            for sub in mod.modules():
                if isinstance(sub, (torch.nn.ModuleList, torch.nn.ModuleDict)):
                    children = (
                        sub.values() if isinstance(sub, torch.nn.ModuleDict) else sub
                    )
                    if any(id(c) in watched_ids for c in children):
                        skip_containers.add(id(sub))

        hooked_submodules: set[int] = set()
        handles: list[Any] = []

        def _make_hooks(bound_entry: tuple[str, str]):
            def _before(_instance, _args):
                ctx = _current.get()
                if ctx is not None and ctx.session is self:
                    _module_stack.set(_module_stack.get() + (bound_entry,))

            def _after(_instance, _args, _output):
                ctx = _current.get()
                if ctx is not None and ctx.session is self:
                    cur = _module_stack.get()
                    if cur and cur[-1] == bound_entry:
                        _module_stack.set(cur[:-1])

            _before._tokenspeed_profile_observer = True
            _after._tokenspeed_profile_observer = True
            return _before, _after

        def _register_subtree(root: torch.nn.Module, prefix: str, depth: int) -> None:
            if depth > max_depth:
                return
            for child_name, child in root.named_children():
                if child is None:
                    continue
                cid = id(child)
                if cid in watched_ids or cid in skip_containers:
                    continue
                rel_path = f"{prefix}.{child_name}" if prefix else child_name
                if cid not in hooked_submodules:
                    hooked_submodules.add(cid)
                    before_fn, after_fn = _make_hooks((rel_path, type(child).__name__))
                    handles.append(child.register_forward_pre_hook(before_fn))
                    handles.append(
                        child.register_forward_hook(after_fn, always_call=True)
                    )
                if (
                    isinstance(child, (torch.nn.ModuleList, torch.nn.ModuleDict))
                    and len(child) > max_list_len
                ):
                    continue
                _register_subtree(child, rel_path, depth + 1)

        with ExitStack() as stack:
            try:
                for entry in modules:
                    mod, lid, name, *rest = entry
                    stack.enter_context(
                        self.watch_module(
                            mod,
                            layer_id=lid,
                            name=name,
                            model_name=rest[0] if rest else None,
                        )
                    )
                for entry in sorted(modules, key=lambda e: e[1] is None):
                    mod = entry[0]
                    if isinstance(mod, torch.nn.Module):
                        _register_subtree(mod, "", 1)
                yield
            finally:
                for handle in handles:
                    handle.remove()

    @contextmanager
    def iteration(
        self, *, iter_id: int, metadata: dict[str, Any] | None = None
    ) -> Iterator[None]:
        if self._active or _current.get() is not None:
            raise RuntimeError("Nested or concurrent session windows are unsupported")
        if iter_id in self._iterations:
            raise ValueError(f"Iteration {iter_id} was already recorded")
        self._iterations.add(iter_id)
        self._active = True
        token = _current.set(_Context(self, iter_id, None, None, metadata))
        mod_stack_token = _module_stack.set(())
        try:
            yield
        finally:
            _module_stack.reset(mod_stack_token)
            _current.reset(token)
            self._active = False

    def report(self, *, costs: CostRegistry) -> dict[str, Any]:
        for stream in self._copy_streams:
            stream.synchronize()
        for snap in self._pending:
            snap.resolve()
        self._pending.clear()
        self._pending_metadata_bytes = 0
        self._copy_streams.clear()
        result: dict[str, Any] = {
            "schema_version": 1,
            "run_id": self.run_id,
            "model_id": self.model_id,
            "rank": self.rank,
            "timing_kind": "cpu_scope",
            "backend": self.backend,
            "execution_mode": "eager",
            "ops": [asdict(r) for r in self.ops],
            "layers": [asdict(r) for r in self.layers],
            "analysis": costs.analyze(self),
        }
        if self._unavailable_snapshots:
            targets = {id(op.tensor_values): op.trace_label for op in self.ops}
            result["unavailable_integer_metadata"] = [
                {"trace_label": targets[key], "name": name, "reason": reason}
                for key, name, reason in self._unavailable_snapshots
                if key in targets
            ]
        return result

    def export(self, path: str | Path, *, costs: CostRegistry) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.report(costs=costs), indent=2) + "\n")


def profiled(*, level: str) -> Callable:
    if level != "layer":
        raise ValueError("Only layer profiling is implemented")

    def decorate(fn: Callable) -> Callable:
        if inspect.iscoroutinefunction(fn) or inspect.isgeneratorfunction(fn):
            raise TypeError("Profiling requires a synchronous function")

        @wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            ctx = _current.get()
            if ctx is None:
                return fn(*args, **kwargs)
            session = ctx.session
            instance = args[0] if args else kwargs.get("self")
            with session.layer(
                instance,
                name=f"{type(instance).__name__}.{fn.__name__}",
                display_name=f"L{session._identities.get(id(instance), (None, None, None))[1]}",
            ):
                return fn(*args, **kwargs)

        wrapped._tokenspeed_profiled_layer = True
        return wrapped

    return decorate


def _profile_argument(arguments: dict[str, Any], path: str) -> Any:
    """Resolve declared storage fields; never execute a property for metadata."""
    pieces = path.split(".")
    value = arguments.get(pieces[0])
    for piece in pieces[1:]:
        if value is None or not piece or piece.startswith("__"):
            return None
        if isinstance(value, dict):
            value = value.get(piece)
        elif isinstance(value, tuple) and piece in getattr(type(value), "_fields", ()):
            value = value[type(value)._fields.index(piece)]
        elif isinstance(value, torch.nn.Module):
            fields_map = vars(value)
            value = (
                fields_map[piece]
                if piece in fields_map
                else next(
                    (
                        fields_map[reg][piece]
                        for reg in ("_parameters", "_buffers", "_modules")
                        if piece in fields_map.get(reg, {})
                    ),
                    None,
                )
            )
        else:
            try:
                value = vars(value).get(piece)
            except TypeError:
                return None
    return value


def wrap_op_for_profiling(
    fn: Callable,
    *,
    spec: KernelSpec,
    profile: OpProfile,
    use_builtin_contract: bool = True,
) -> Callable:
    """Collect an existing synchronous function without changing its dispatch."""
    target = _unwrap_partial(fn)
    if (
        not inspect.isfunction(target)
        or inspect.iscoroutinefunction(target)
        or inspect.isgeneratorfunction(target)
    ):
        raise TypeError(
            "OpProfile currently supports synchronous registered functions only"
        )
    signature = inspect.signature(fn)
    scalar_names = profile.scalar_args + tuple(
        name
        for name, values in spec.traits.items()
        if len(values) > 1
        and name in signature.parameters
        and name not in profile.scalar_args + profile.integer_tensor_args
    )
    metadata_args = scalar_names + profile.integer_tensor_args + profile.tensor_args
    if any(n.split(".", 1)[0] not in signature.parameters for n in metadata_args):
        raise ValueError("Profile metadata arguments must name function parameters")
    if len(metadata_args) != len(set(metadata_args)):
        raise ValueError("Profile metadata arguments must be distinct")
    op_name = f"{spec.family}.{spec.mode}"
    static_traits = {
        name: next(iter(values))
        for name, values in spec.traits.items()
        if len(values) == 1 and type(next(iter(values))) in _SCALAR_TYPES
    }

    fallback_contract = default_engine_contract(spec) if use_builtin_contract else None

    @wraps(target)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        ctx = _current.get()
        if ctx is None or _recording_op.get() is not None:
            return fn(*args, **kwargs)
        session = ctx.session
        inputs: dict[str, TensorDescription] = {}
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        input_storage: dict = {}
        for k, v in bound.arguments.items():
            _describe(v, k, inputs, input_storage)
        for name in profile.tensor_args:
            _describe(_profile_argument(bound.arguments, name), name, inputs)
        scalar_args = {
            **(ctx.metadata or {}),
            "profile_rank": session.rank,
        }
        _record_torch_execution_context(bound.arguments, scalar_args)
        tensor_values: dict[str, tuple[int, ...] | None] = {}
        for name in scalar_names:
            val = _profile_argument(bound.arguments, name)
            vals = val if isinstance(val, tuple) else (val,)
            if any(type(item) not in _SCALAR_TYPES for item in vals):
                if name in profile.scalar_args:
                    raise TypeError(
                        f"Profile argument {name} must contain host scalars"
                    )
                continue
            scalar_args[name] = val
        ckey = (ctx.iter_id, ctx.layer_id)
        inner_id = session._counts.get(ckey, 0)
        session._counts[ckey] = inner_id + 1
        outputs: dict[str, TensorDescription] = {}
        mod_stack = _module_stack.get()
        op_module_path = mod_stack[-1][0] if mod_stack else None
        op_module_type = "/".join(cls for _, cls in mod_stack) if mod_stack else None
        autocast = (
            torch.is_autocast_enabled("cuda")
            or torch.is_autocast_enabled("cpu")
            or (
                hasattr(torch, "npu")
                and torch.npu.is_available()
                and torch.is_autocast_enabled("npu")
            )
        )
        error, start = None, time.perf_counter_ns()
        label = session.trace_label(
            level="op",
            name=op_name,
            iter_id=ctx.iter_id,
            layer_id=ctx.layer_id,
            occurrence=ctx.occurrence,
            inner_id=inner_id,
        )
        t_op, t_in, t_val = (
            _recording_op.set(scalar_args),
            _recording_inputs.set(inputs),
            _recording_values.set(tensor_values),
        )
        try:
            if spec.solution:
                record_selected_kernel(
                    spec.name,
                    spec.solution,
                    implementation=fn,
                    default_contract=fallback_contract,
                )
            for name in profile.integer_tensor_args:
                val = _profile_argument(bound.arguments, name)
                _describe(val, name, inputs)
                tensor_values[name] = None
                if (
                    isinstance(val, torch.Tensor)
                    and 1 <= val.ndim <= 2
                    and val.dtype in (torch.int32, torch.int64)
                    and val.is_contiguous()
                    and val.numel() <= profile.integer_tensor_max_elements
                ):
                    session.snapshot_integer_values(val.view(-1), tensor_values, name)
            if profile.metadata_preparer is not None:
                profile.metadata_preparer(bound.arguments)
            start = time.perf_counter_ns()
            with session.record_func(label, display_name=op_name):
                result = fn(*args, **kwargs)
        except BaseException as exc:
            error = type(exc).__name__
            raise
        else:
            output_storage: dict = {}
            _describe(result, "return", outputs, output_storage)
            scalar_args["output_aliases"] = tuple(
                f"{o}={i}"
                for o, ov in output_storage.items()
                for i, iv in input_storage.items()
                if ov == iv
            )
            return result
        finally:
            _recording_op.reset(t_op)
            _recording_inputs.reset(t_in)
            _recording_values.reset(t_val)
            session.ops.append(
                OpRecord(
                    ctx.iter_id,
                    ctx.layer_id,
                    ctx.occurrence,
                    inner_id,
                    op_name,
                    spec.name,
                    profile.cost_rule,
                    inputs,
                    outputs,
                    start,
                    time.perf_counter_ns() - start,
                    error,
                    label,
                    autocast,
                    scalar_args,
                    tensor_values,
                    static_traits,
                    op_module_path,
                    op_module_type,
                )
            )

    return wrapped


@dataclass(frozen=True)
class ComputeComponent:
    useful_flops: int
    compute_type: str | None
    contract_id: str | None = None
    missing_reason: str | None = None

    def __post_init__(self) -> None:
        if type(self.useful_flops) is not int or self.useful_flops < 0:
            raise ValueError("Component FLOPs must be nonnegative integers")
        if self.compute_type is not None and (
            not isinstance(self.compute_type, str)
            or not self.compute_type.endswith(_ENGINE_CONTRACT_SUFFIXES)
        ):
            raise ValueError("Component type must identify precision and engine")


def record_integer_selection(name: str, producer: Callable[[], torch.Tensor]) -> None:
    ctx, values, inputs = (
        _current.get(),
        _recording_values.get(),
        _recording_inputs.get(),
    )
    if ctx is None or values is None or inputs is None:
        return
    values[name] = None
    if ctx.session._timeline is not None:
        ctx.session._timeline.snapshot_integer_selection(producer, values, inputs, name)
    elif ctx.session.backend == "torch":
        _snapshot_selection(ctx.session, producer, values, inputs, name)


def profile_function(
    family: str, name: str, *, profile: OpProfile, implementation: str | None = None
) -> Callable:
    from tokenspeed_kernel.registry import KernelSpec

    def decorate(fn: Callable) -> Callable:
        return wrap_op_for_profiling(
            fn,
            spec=KernelSpec(
                name=fn.__name__ if implementation is None else implementation,
                family=family,
                mode=name,
            ),
            profile=profile,
        )

    return decorate


def prepare_torch_dense_gemm_metadata(
    arguments: dict[str, Any],
    *,
    lhs_name: str = "A",
    rhs_name: str = "B",
    allow_bf16_fp32: bool = False,
) -> None:
    """Record explicit CUDA BLAS or Ascend Cube compute_type for dense PyTorch GEMMs."""
    metadata = current_op_metadata()
    if metadata is None or torch.version.hip is not None:
        return
    lhs, rhs = arguments.get(lhs_name), arguments.get(rhs_name)
    if not (isinstance(lhs, torch.Tensor) and isinstance(rhs, torch.Tensor)):
        return
    on_npu = lhs.device.type == "npu" and rhs.device.type == "npu"
    on_cuda = lhs.is_cuda and rhs.is_cuda
    if not (on_cuda or on_npu):
        return
    if on_cuda and torch.is_autocast_enabled("cuda"):
        return
    if on_npu:
        try:
            if torch.is_autocast_enabled("npu"):
                return
        except (AttributeError, RuntimeError):
            pass
    if lhs.dtype == rhs.dtype:
        dtype = lhs.dtype
    elif allow_bf16_fp32 and lhs.dtype == torch.bfloat16 and rhs.dtype == torch.float32:
        dtype = torch.float32
    else:
        return
    out_dtype = arguments.get("out_dtype")
    if isinstance(out_dtype, torch.dtype) and out_dtype not in (dtype, torch.float32):
        return
    if on_npu:
        compute_type = {
            torch.bfloat16: "bf16_cube",
            torch.float16: "fp16_cube",
            torch.float32: "fp32_cube",
        }.get(dtype)
        if compute_type is not None:
            metadata["compute_type"] = compute_type
            metadata["compute_type_source"] = "torch_npu_cube_contract.v1"
        return
    compute_type = {torch.bfloat16: "bf16_tensor", torch.float16: "fp16_tensor"}.get(
        dtype
    )
    if dtype == torch.float32:
        allow_tf32 = getattr(torch.backends.cuda.matmul, "allow_tf32", None)
        prec = torch.get_float32_matmul_precision()
        compute_type = (
            "tf32_tensor"
            if allow_tf32 is True or prec in {"high", "medium"}
            else "fp32_simt" if allow_tf32 is False and prec == "highest" else None
        )
    if compute_type is not None:
        metadata["compute_type"] = compute_type
        metadata["compute_type_source"] = "torch_cuda_blas_contract.v1"


def prepare_half_tensor_metadata(
    arguments: dict[str, Any], *, operand: str = "q"
) -> None:
    """Record BF16/FP16 Tensor Core compute_type for CUDA FlashAttention/FlashMLA."""
    metadata = current_op_metadata()
    if (
        metadata is None
        or torch.version.hip is not None
        or torch.is_autocast_enabled("cuda")
        or arguments.get("is_fp8_kvcache") is True
    ):
        return
    tensor = arguments.get(operand)
    if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
        return
    ct = {torch.bfloat16: "bf16_tensor", torch.float16: "fp16_tensor"}.get(tensor.dtype)
    if ct is not None:
        metadata["compute_type"] = ct
        metadata["compute_type_source"] = "flash_cuda_tensor_contract.v1"


_BITMAP_UNIQUE_MAX_DOMAIN = 1_048_576


def count_unique_valid_gpu(
    indices: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    max_domain: int,
) -> torch.Tensor:
    """Count unique valid non-negative integer indices on GPU without host sync.

    CUDA Graph capture-safe: uses a bounded bitmap scatter when
    ``0 < max_domain <= 1_048_576`` and falls back to static-shape ``torch.sort``
    transition counting for larger domains (e.g. >1M KV-pool rows).
    """
    flat = indices.reshape(-1)
    if flat.numel() == 0:
        return torch.zeros((), dtype=torch.int64, device=flat.device)
    mask = valid_mask.reshape(-1)
    if 0 < max_domain <= _BITMAP_UNIQUE_MAX_DOMAIN:
        seen = torch.zeros(max_domain + 1, dtype=torch.uint8, device=flat.device)
        safe = torch.where(mask, flat, max_domain).to(torch.int64)
        seen.scatter_(0, safe, 1)
        return seen[:max_domain].sum(dtype=torch.int64)
    sort_dtype = torch.int32 if 0 < max_domain <= 0x7FFF_FFFF else torch.int64
    masked = torch.where(mask, flat.to(sort_dtype), -1)
    ordered = torch.sort(masked).values
    is_valid = ordered >= 0
    if ordered.numel() == 1:
        return is_valid.sum(dtype=torch.int64)
    is_new = torch.empty_like(is_valid)
    is_new[0] = is_valid[0]
    is_new[1:] = is_valid[1:] & (ordered[1:] != ordered[:-1])
    return is_new.sum(dtype=torch.int64)


_TRITON_ROUTE_SUMMARY_KERNEL: Any = None


def _get_triton_route_summary_kernel():
    global _TRITON_ROUTE_SUMMARY_KERNEL
    if _TRITON_ROUTE_SUMMARY_KERNEL is not None:
        return _TRITON_ROUTE_SUMMARY_KERNEL
    from tokenspeed_kernel._triton import tl, triton

    @triton.jit
    def _summarize_local_routes_kernel(
        topk_ptr,
        out_ptr,
        n_elements,
        first_local,
        num_local,
        NUM_BINS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        local_count = tl.zeros((), dtype=tl.int64)
        seen = tl.zeros((NUM_BINS,), dtype=tl.int32)
        for start in range(0, n_elements, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            mask = offs < n_elements
            ids = tl.load(topk_ptr + offs, mask=mask, other=-1).to(tl.int64)
            local_idx = ids - first_local
            in_range = mask & (local_idx >= 0) & (local_idx < num_local)
            local_count += tl.sum(in_range.to(tl.int64), axis=0)
            safe_idx = tl.where(in_range, local_idx, num_local).to(tl.int32)
            seen += tl.histogram(safe_idx, NUM_BINS)
        bins = tl.arange(0, NUM_BINS)
        unique_local = tl.sum(((seen > 0) & (bins < num_local)).to(tl.int64), axis=0)
        tl.store(out_ptr + 0, local_count)
        tl.store(out_ptr + 1, unique_local)

    _TRITON_ROUTE_SUMMARY_KERNEL = _summarize_local_routes_kernel
    return _TRITON_ROUTE_SUMMARY_KERNEL


def summarize_local_routes_tensor(
    topk_ids: torch.Tensor, first_local: int, num_local: int
) -> torch.Tensor:
    """Compute [local_count, unique_local] in 1 CUDA-Graph-safe Triton kernel when profiling."""
    with observer_scope():
        if topk_ids.is_cuda and 0 < num_local < 4096:
            try:
                from tokenspeed_kernel._triton import triton

                kernel = _get_triton_route_summary_kernel()
                num_bins = max(2, triton.next_power_of_2(num_local + 1))
                out = torch.empty(2, dtype=torch.int64, device=topk_ids.device)
                kernel[(1,)](
                    topk_ids.view(-1),
                    out,
                    topk_ids.numel(),
                    first_local,
                    num_local,
                    NUM_BINS=num_bins,
                    BLOCK_N=1024,
                )
                return out
            except Exception:
                pass
        local_idx = topk_ids - first_local
        local_mask = (local_idx >= 0) & (local_idx < num_local)
        local_count = local_mask.sum(dtype=torch.int64)
        unique_local = count_unique_valid_gpu(
            local_idx, local_mask, max_domain=num_local
        )
        return torch.stack((local_count, unique_local))


def _prepare_vocab_shard_embedding_metadata(arguments: dict[str, Any]) -> None:
    """Record exact unique local row count for large embedding lookups without host sync."""
    weight = arguments.get("weight")
    indices = arguments.get("indices")
    org_range = arguments.get("org_range")
    added_range = arguments.get("added_range")
    num_org_padding = arguments.get("num_org_padding")
    if (
        not isinstance(weight, torch.Tensor)
        or not isinstance(indices, torch.Tensor)
        or indices.ndim != 1
        or indices.dtype not in (torch.int32, torch.int64)
        or not indices.is_contiguous()
        or indices.numel() <= 4096
        or org_range is None
        or added_range is None
        or type(num_org_padding) is not int
    ):
        return
    org_start, org_end = org_range
    added_start, added_end = added_range
    offset = added_start - (org_end - org_start) - num_org_padding
    rows = weight.shape[0]

    def _count_unique_local_rows() -> torch.Tensor:
        with observer_scope():
            ids = indices.to(torch.int64)
            is_org = (ids >= org_start) & (ids < org_end)
            is_added = (ids >= added_start) & (ids < added_end)
            local = torch.where(is_org, ids - org_start, ids - offset)
            valid = (is_org | is_added) & (local >= 0) & (local < rows)
            return count_unique_valid_gpu(local, valid, max_domain=rows).view(1)

    record_integer_selection("unique_local_rows", _count_unique_local_rows)


def _prepare_dsa_prefill_metadata(arguments: dict[str, Any]) -> None:
    """Record valid KV count and unique KV rows for sparse DSA prefill without host sync."""
    topk_slots = arguments.get("topk_slots")
    topk_lens = arguments.get("topk_lens")
    kv_cache = arguments.get("kv_cache")
    sparse_kv_cache = arguments.get("sparse_kv_cache")
    cache = sparse_kv_cache if sparse_kv_cache is not None else kv_cache
    if not isinstance(topk_slots, torch.Tensor) or not topk_slots.is_cuda:
        return
    num_kv_rows = 1
    if isinstance(cache, torch.Tensor) and cache.ndim >= 2:
        for d in cache.shape[:-1]:
            num_kv_rows *= d
    else:
        num_kv_rows = 0

    def _summarize_dsa_kv() -> torch.Tensor:
        with observer_scope():
            slots = topk_slots.reshape(-1)
            if slots.numel() == 0:
                valid_kv = slots.new_zeros((), dtype=torch.int64)
                unique_rows = valid_kv.new_zeros(())
            else:
                if num_kv_rows > 0:
                    valid = (slots >= 0) & (slots < num_kv_rows)
                else:
                    valid = slots >= 0
                if (
                    isinstance(topk_lens, torch.Tensor)
                    and topk_lens.is_cuda
                    and topk_slots.ndim == 2
                    and topk_lens.ndim == 1
                    and topk_lens.shape[0] == topk_slots.shape[0]
                ):
                    cols = torch.arange(
                        topk_slots.shape[1], device=slots.device, dtype=topk_lens.dtype
                    )
                    valid = valid & (
                        cols.unsqueeze(0) < topk_lens.clamp(min=0).unsqueeze(1)
                    ).reshape(-1)
                valid_kv = valid.sum(dtype=torch.int64)
                unique_rows = count_unique_valid_gpu(
                    slots, valid, max_domain=num_kv_rows
                )
            return torch.stack((valid_kv, unique_rows))

    record_integer_selection("dsa_kv_summary", _summarize_dsa_kv)


def _prepare_mha_decode_metadata(arguments: dict[str, Any]) -> None:
    """Record causal visible pairs, touched KV rows, and engine contract for MHA decode."""
    metadata = current_op_metadata()
    q = arguments.get("q")
    v_cache = arguments.get("v_cache")
    if (
        metadata is not None
        and torch.version.hip is None
        and not torch.is_autocast_enabled("cuda")
        and isinstance(q, torch.Tensor)
        and isinstance(v_cache, torch.Tensor)
        and q.is_cuda
        and v_cache.is_cuda
        and q.dtype == v_cache.dtype
    ):
        ct = {torch.bfloat16: "bf16_tensor", torch.float16: "fp16_tensor"}.get(q.dtype)
        if ct is not None:
            metadata["compute_type"] = ct
            metadata["compute_type_source"] = f"mha.triton_mha_decode.{ct}.v1"

    cache_seqlens = arguments.get("cache_seqlens")
    if not isinstance(cache_seqlens, torch.Tensor) or not cache_seqlens.is_cuda:
        return
    window_left = arguments.get("window_left", -1)
    window_sink = arguments.get("window_sink", 0)
    max_seqlen_q = arguments.get("max_seqlen_q", 1)
    wl = int(window_left) if window_left is not None else -1
    ws = int(window_sink) if window_sink is not None else 0
    mq = max(int(max_seqlen_q) if max_seqlen_q is not None else 1, 1)

    def _summarize_mha_kv() -> torch.Tensor:
        lens = cache_seqlens.clamp(min=0).to(torch.int64)
        q_idx = torch.arange(mq, device=lens.device, dtype=torch.int64)
        causal_ends = (lens.unsqueeze(1) - mq + 1 + q_idx.unsqueeze(0)).clamp(min=0)
        if wl >= 0:
            visible = causal_ends.clamp(max=wl + 1 + max(ws, 0))
            touched = lens.clamp(max=wl + mq + max(ws, 0))
        else:
            visible = causal_ends
            touched = lens
        return torch.stack((visible.sum(), touched.sum()))

    record_integer_selection("mha_decode_kv_sum", _summarize_mha_kv)


_FP8_BLOCK_MM_V2 = OpProfile(cost_rule="fp8_block_mm.v2")
_FP8_SCALED_MM_V1 = OpProfile(cost_rule="fp8_scaled_mm.v1")
_NVFP4_MM_V1 = OpProfile(cost_rule="nvfp4_mm.v1")
_DENSE_MV_V1 = OpProfile(cost_rule="dense_mv.v1")
_DENSE_ROUTER_V1 = OpProfile(cost_rule="dense_router.v1")
_GROUPED_BF16_V1 = OpProfile(cost_rule="grouped_bf16_projection.v1")

_BUILTIN_OP_PROFILES: dict[tuple[str, str, str], OpProfile] = {
    ("gemm", "mm", "torch_mm"): OpProfile(
        "torch_mm.v1", metadata_preparer=prepare_torch_dense_gemm_metadata
    ),
    ("gemm", "bmm", "torch_bmm"): OpProfile(
        "torch_bmm.v1", metadata_preparer=prepare_torch_dense_gemm_metadata
    ),
    ("gemm", "mm", "flashinfer_mm_bf16_small_n_splitk"): OpProfile("torch_mm.v1"),
    ("gemm", "mm", "deepgemm_mm_fp8_blockscale"): OpProfile("fp8_block_mm.v1"),
    ("gemm", "mm", "hopper_mm_fp8_blockscale"): OpProfile("fp8_block_mm.v1"),
    **{
        ("gemm", mode, name): _FP8_BLOCK_MM_V2
        for mode, name in (
            ("mm", "deepgemm_mm_fp8_blockscale_packed"),
            ("mm", "triton_mm_fp8_blockscale"),
            ("bmm", "triton_bmm_fp8_blockscale"),
            ("mm", "flashinfer_mm_fp8_blockscale"),
            ("mm", "flashinfer_mm_mxfp8"),
            ("mm", "trtllm_cutedsl_mm_fp8_blockscale"),
            ("mm", "trtllm_cutedsl_mm_fp8_blockscale_large_m"),
            ("mm", "torch_mm_fp8_blockscale"),
            ("bmm", "torch_bmm_fp8_blockscale"),
        )
    },
    **{
        ("gemm", mode, name): _FP8_SCALED_MM_V1
        for mode, name in (
            ("mm", "torch_mm_fp8_scaled"),
            ("mm", "torch_mm_fp8_scaled_mnk"),
            ("mm", "torch_mm_fp8_scaled_nkm"),
            ("bmm", "torch_bmm_fp8_scaled"),
            ("mm", "triton_mm_fp8_scaled"),
            ("mm", "triton_mm_fp8_channel_small_m"),
            ("mm", "flashinfer_mm_fp8_tensor_scaled"),
            ("mm", "cute_dsl_mm_fp8_tensor_scaled_m1"),
        )
    },
    **{
        ("gemm", "mm", name): _NVFP4_MM_V1
        for name in (
            "cublaslt_mm_nvfp4",
            "flashinfer_mm_nvfp4",
            "flashinfer_cute_dsl_mm_nvfp4",
            "flashinfer_cute_dsl_mm_nvfp4_a16",
        )
    },
    ("gemm", "mv", "torch_decode_gemv"): OpProfile(
        "dense_mv.v1",
        metadata_preparer=partial(
            prepare_torch_dense_gemm_metadata,
            lhs_name="x",
            rhs_name="weight",
            allow_bf16_fp32=True,
        ),
    ),
    **{
        ("gemm", "mv", name): _DENSE_MV_V1
        for name in (
            "triton_rowcta_gemv",
            "torch_simt_gemm_fp32",
        )
    },
    ("gemm", "router_projection", "cute_dsl_ll_bf16_router"): _DENSE_ROUTER_V1,
    ("gemm", "dsv4_linear_fp32", "cuda_dsv3_dsv4_linear_fp32"): _DENSE_ROUTER_V1,
    ("gemm", "dsv4_linear_fp32", "cute_dsl_dsv4_linear_fp32"): _DENSE_ROUTER_V1,
    (
        "gemm",
        "grouped_bf16_projection",
        "torch_grouped_bf16_projection",
    ): _GROUPED_BF16_V1,
    (
        "gemm",
        "grouped_bf16_projection",
        "grouped_bf16_projection_rowcta",
    ): _GROUPED_BF16_V1,
    ("attention", "attn_merge_state", "cuda_attn_merge_state"): OpProfile(
        "attention_merge_state.v1"
    ),
    ("attention", "attn_merge_state", "triton_attn_merge_state"): OpProfile(
        "attention_merge_state.v1"
    ),
    ("attention", "mla_prologue", "triton_mla_prologue"): OpProfile(
        "mla_nope_prologue.v1"
    ),
    ("attention", "dsa_prefill", "triton_dsa_prefill"): OpProfile(
        "dsa_prefill.v1",
        scalar_args=(
            "max_seqlen_k",
            "qk_nope_head_dim",
            "kv_lora_rank",
            "qk_rope_head_dim",
            "page_size",
            "return_lse",
        ),
        metadata_preparer=_prepare_dsa_prefill_metadata,
    ),
    ("attention", "dsa_decode", "triton_dsa_decode"): OpProfile(
        "dsa_decode.v1",
        scalar_args=(
            "max_seqlen_k",
            "qk_nope_head_dim",
            "kv_lora_rank",
            "qk_rope_head_dim",
            "page_size",
            "q_len_per_req",
            "return_lse",
        ),
        metadata_preparer=_prepare_dsa_prefill_metadata,
    ),
    (
        "attention",
        "mha_decode_with_kvcache",
        "triton_mha_decode_with_kvcache",
    ): OpProfile(
        "mha_decode_with_kvcache.v1",
        scalar_args=(
            "max_seqlen_k",
            "max_seqlen_q",
            "window_left",
            "window_sink",
            "return_lse",
        ),
        metadata_preparer=_prepare_mha_decode_metadata,
    ),
    ("quantization", "fp8_with_scale", "trtllm_quantize_fp8_with_scale"): OpProfile(
        "fp8_token_group_128.v1"
    ),
    ("quantization", "fp8_with_scale", "trtllm_quantize_fp8_mn_major"): OpProfile(
        "fp8_token_group_128.v1"
    ),
    ("embedding", "vocab_shard_embedding", "triton_vocab_shard_embedding"): OpProfile(
        "vocab_shard_embedding.v1",
        scalar_args=("org_range", "num_org_padding", "added_range"),
        integer_tensor_args=("indices",),
        metadata_preparer=_prepare_vocab_shard_embedding_metadata,
    ),
}

_BUILTIN_ENGINE_CONTRACTS: dict[tuple[str, str, str], tuple[str, str]] = {
    ("attention", "mla_decode_with_kvcache", "triton_mla_decode_with_kvcache"): (
        "fp32_simt",
        "mla.triton_decode.fp32_simt.v1",
    ),
    ("attention", "mla_project_value", "aok_mla_project_value"): (
        "bf16_tensor",
        "mla.aok_project_value.bf16_tensor.v1",
    ),
    ("attention", "dsa_prefill", "triton_dsa_prefill"): (
        "bf16_tensor",
        "dsa.triton_dsa_prefill.bf16_tensor.v1",
    ),
    ("attention", "dsa_decode", "triton_dsa_decode"): (
        "bf16_tensor",
        "dsa.triton_dsa_decode.bf16_tensor.v1",
    ),
    ("moe", "apply", "flashinfer_cutlass_fp8_moe_apply"): (
        "fp8_e4m3_tensor",
        "moe.flashinfer_cutlass_fp8.fp8_e4m3_tensor.v1",
    ),
    ("moe", "apply", "ascend_bf16_precomputed_moe_apply"): (
        "bf16_cube",
        "moe.ascend_bf16_precomputed.bf16_cube.v1",
    ),
    ("moe", "apply", "ascend_int8_precomputed_moe_apply"): (
        "int8_cube",
        "moe.ascend_int8_precomputed.int8_cube.v1",
    ),
    ("moe", "apply", "ascend_longcat_mora_moe_apply"): (
        "bf16_cube",
        "moe.ascend_longcat_mora.bf16_cube.v1",
    ),
    ("moe", "apply", "ascend_aligned_mora_moe_apply"): (
        "bf16_cube",
        "moe.ascend_aligned_mora.bf16_cube.v1",
    ),
    ("moe", "apply", "ascend_longcat_bf16_moe_apply"): (
        "bf16_cube",
        "moe.ascend_longcat_bf16.bf16_cube.v1",
    ),
    ("moe", "apply", "ascend_chain_bf16_moe_apply"): (
        "bf16_cube",
        "moe.ascend_chain_bf16.bf16_cube.v1",
    ),
    ("moe", "apply", "ascend_routed_chain_int8_precomputed_moe_apply"): (
        "int8_cube",
        "moe.ascend_routed_chain_int8.int8_cube.v1",
    ),
    **{
        ("gemm", mode, name): ("fp8_e4m3_tensor", f"gemm.{name}.fp8_e4m3_tensor.v1")
        for mode, name in (
            ("mm", "deepgemm_mm_fp8_blockscale"),
            ("mm", "hopper_mm_fp8_blockscale"),
            ("mm", "deepgemm_mm_fp8_blockscale_packed"),
            ("mm", "triton_mm_fp8_blockscale"),
            ("bmm", "triton_bmm_fp8_blockscale"),
            ("mm", "flashinfer_mm_fp8_blockscale"),
            ("mm", "flashinfer_mm_mxfp8"),
            ("mm", "trtllm_cutedsl_mm_fp8_blockscale"),
            ("mm", "trtllm_cutedsl_mm_fp8_blockscale_large_m"),
            ("mm", "torch_mm_fp8_scaled"),
            ("mm", "triton_mm_fp8_scaled"),
            ("mm", "triton_mm_fp8_channel_small_m"),
            ("mm", "flashinfer_mm_fp8_tensor_scaled"),
        )
    },
    **{
        ("gemm", "mm", name): ("nvfp4_tensor", f"gemm.{name}.nvfp4_tensor.v1")
        for name in (
            "cublaslt_mm_nvfp4",
            "flashinfer_mm_nvfp4",
            "flashinfer_cute_dsl_mm_nvfp4",
        )
    },
    ("gemm", "mm", "flashinfer_cute_dsl_mm_nvfp4_a16"): (
        "bf16_tensor",
        "gemm.flashinfer_cute_dsl_mm_nvfp4_a16.bf16_tensor.v1",
    ),
    ("gemm", "mm", "flashinfer_mm_bf16_small_n_splitk"): (
        "bf16_tensor",
        "gemm.flashinfer_mm_bf16_small_n_splitk.bf16_tensor.v1",
    ),
    **{
        ("gemm", mode, name): ("fp32_simt", f"gemm.{name}.fp32_simt.v1")
        for mode, name in (
            ("mm", "cute_dsl_mm_fp8_tensor_scaled_m1"),
            ("mv", "triton_rowcta_gemv"),
            ("mv", "triton_rowcta_gemm_fp32"),
            ("dsv4_linear_fp32", "cuda_dsv3_dsv4_linear_fp32"),
            ("grouped_bf16_projection", "grouped_bf16_projection_rowcta"),
        )
    },
}


def default_op_profile(spec: KernelSpec) -> OpProfile | None:
    return _BUILTIN_OP_PROFILES.get((spec.family, spec.mode, spec.name))


def default_engine_contract(spec: KernelSpec) -> tuple[str, str] | None:
    return _BUILTIN_ENGINE_CONTRACTS.get((spec.family, spec.mode, spec.name))


def record_compiled_kernel(compiled: Any, *, contract_id: str) -> None:
    """Retain the actual launch-returned Triton artifact during collection only."""
    metadata = current_op_metadata()
    if metadata is None or compiled is None:
        return
    asm = getattr(compiled, "asm", {})
    ptx, ttir = asm.get("ptx", ""), asm.get("ttir", "")
    if not isinstance(ptx, str) or not isinstance(ttir, str):
        return
    metadata["compiled_contract_id"] = contract_id
    metadata["compiled_kernel_hash"] = str(getattr(compiled, "hash", ""))
    for k, v in (("ptx", ptx), ("ttir", ttir)):
        metadata[f"compiled_{k}_sha256"] = hashlib.sha256(v.encode()).hexdigest()
    if isinstance(cubin := asm.get("cubin"), bytes):
        metadata["compiled_cubin_sha256"] = hashlib.sha256(cubin).hexdigest()
    source = getattr(getattr(getattr(compiled, "src", None), "fn", None), "src", None)
    if isinstance(source, str):
        metadata["compiled_source_sha256"] = hashlib.sha256(source.encode()).hexdigest()
    target = re.search(r"\.target\s+sm_([0-9]+[a-z]?)", ptx)
    metadata["compiled_target"] = target.group(1) if target else None
    metadata["compiled_dot_tf32"] = bool(
        re.search(r"mma\.sync\.aligned\.[^;\n]*\.f32\.tf32\.tf32\.f32", ptx)
        and re.search(r"inputPrecision\s*=\s*tf32(?:[>,\s]|$)", ttir)
        and not re.search(r"tf32x[36]|bf16x[369]", ttir)
    )
    metadata["compiled_bf16_mul_fp32_add"] = (
        "mul.bf16x2" in ptx
        and "add.f32" in ptx
        and "fma.rn.bf16" not in ptx
        and "fma.rn.f32" not in ptx
    )


def record_torch_bf16_add(
    output: torch.Tensor, shared: torch.Tensor, result: torch.Tensor
) -> None:
    if (metadata := current_op_metadata()) is not None:
        metadata["pytorch_add_source_branch"] = "torch.Tensor.__add__:alpha1"


@dataclass(frozen=True)
class OpCost:
    useful_flops: int
    executed_flops: int | None
    logical_read_bytes: int
    logical_write_bytes: int
    estimated_hbm_bytes: int | None
    rule: str
    assumptions: tuple[str, ...]
    compute_type: str | None = None
    communication: CollectiveTraffic | None = None
    compute_components: tuple[ComputeComponent, ...] | None = None
    host_mapped_read_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.compute_components is not None:
            if any(
                not isinstance(i, ComputeComponent) for i in self.compute_components
            ):
                raise ValueError("Expected ComputeComponent entries")
            if (
                sum(i.useful_flops for i in self.compute_components)
                != self.useful_flops
            ):
                raise ValueError(
                    "Compute components must exactly partition useful FLOPs"
                )


class CostRegistry:
    """Explicit offline rule registry; missing costs remain unavailable."""

    def __init__(self) -> None:
        self._rules: dict[str, Callable[[OpRecord], OpCost]] = {}
        self._engine_resolver: (
            Callable[[OpRecord, OpCost, dict], dict | None] | None
        ) = None

    def get(self, name: str) -> Callable[[OpRecord], OpCost] | None:
        return self._rules.get(name)

    def register(
        self,
        name: str,
        rule: Callable[[OpRecord], OpCost],
        *,
        override: bool = False,
    ) -> None:
        if name in self._rules and not override:
            raise ValueError(f"Duplicate cost rule: {name}")
        self._rules[name] = rule

    def register_engine_resolver(
        self, resolver: Callable[[OpRecord, OpCost, dict], dict | None]
    ) -> None:
        if self._engine_resolver is not None:
            raise ValueError("Selected-engine resolver already registered")
        self._engine_resolver = resolver

    def analyze_recorded(
        self, report: dict, *, engine_context: dict[str, dict] | None = None
    ) -> dict:
        session = ProfileSession(
            run_id=report["run_id"],
            model_id=report["model_id"],
            rank=report["rank"],
            backend="none",
        )
        for item in report["ops"]:
            op = dict(item)
            for key in ("inputs", "outputs"):
                op[key] = {
                    name: TensorDescription(
                        **{
                            **v,
                            "shape": tuple(v["shape"]),
                            "stride": tuple(v["stride"]),
                        }
                    )
                    for name, v in op[key].items()
                }
            if isinstance(op.get("scalar_args", {}).get("ranks"), list):
                op["scalar_args"] = {
                    **op["scalar_args"],
                    "ranks": tuple(op["scalar_args"]["ranks"]),
                }
            session.ops.append(OpRecord(**op))
        session.layers = [LayerRecord(**item) for item in report["layers"]]
        return self.analyze(session, engine_context=engine_context)

    def _resolve_engine_proof(
        self, op: OpRecord, cost: OpCost, context: dict | None
    ) -> dict | None:
        eager = (
            context is not None
            and context.get("attribution_mode") == "eager_nvtx_gpu_projection"
        )
        proof = (
            self._engine_resolver(op, cost, context)
            if self._engine_resolver and context is not None
            else None
        )
        if (
            eager
            and cost.useful_flops
            and (
                proof is None
                or (
                    "unavailable_reason" not in proof
                    and (
                        not context.get("complete_join")
                        or proof.get("status") != "bound"
                    )
                )
            )
        ):
            return {
                "status": "unavailable",
                "attribution_mode": context["attribution_mode"],
                "scope_identity": context["scope_identity"],
                "unavailable_reason": context.get("incomplete_join_reason")
                or "eager native compute engine proof unavailable",
            }
        return proof

    def _apply_engine_proof(self, cost: OpCost, proof: dict, *, eager: bool) -> OpCost:
        if "unavailable_reason" in proof:
            return replace(
                cost,
                compute_type=None,
                compute_components=(
                    ComputeComponent(
                        cost.useful_flops,
                        None,
                        missing_reason=proof["unavailable_reason"],
                    ),
                ),
            )
        components = tuple(ComputeComponent(**item) for item in proof["components"])
        if eager and any(
            i.useful_flops and i.compute_type is not None and not i.contract_id
            for i in components
        ):
            raise ValueError(
                "Eager engine proof needs a reviewed component contract ID"
            )
        known: dict[str, int] = {}
        for i in cost.compute_components or ():
            if i.compute_type is not None:
                known[i.compute_type] = known.get(i.compute_type, 0) + i.useful_flops
        if cost.compute_components is None and cost.compute_type is not None:
            known[cost.compute_type] = (
                known.get(cost.compute_type, 0) + cost.useful_flops
            )
        proposed: dict[str | None, int] = {}
        for i in components:
            proposed[i.compute_type] = proposed.get(i.compute_type, 0) + i.useful_flops
        if any(proposed.get(k, 0) < amt for k, amt in known.items()):
            raise ValueError(
                "Selected-engine evidence conflicts with the existing source contract"
            )
        return replace(cost, compute_type=None, compute_components=components)

    def analyze(
        self, session: ProfileSession, *, engine_context: dict[str, dict] | None = None
    ) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        groups: dict[tuple[int, int | None, int | None], list[dict[str, Any]]] = {}
        layer_models = {
            (ly.iter_id, ly.layer_id, ly.occurrence): ly.model_name
            for ly in session.layers
        }
        for op in session.ops:
            rule = self._rules.get(op.cost_rule) if op.cost_rule is not None else None
            cost = reason = engine_proof = None
            if op.error is not None:
                reason = f"op failed: {op.error}"
            elif rule is None:
                reason = "cost rule unavailable"
            else:
                try:
                    cost = rule(op)
                    ctx = (engine_context or {}).get(op.trace_label)
                    engine_proof = self._resolve_engine_proof(op, cost, ctx)
                    if engine_proof is not None:
                        eager = (
                            ctx is not None
                            and ctx.get("attribution_mode")
                            == "eager_nvtx_gpu_projection"
                        )
                        cost = self._apply_engine_proof(cost, engine_proof, eager=eager)
                except ValueError as exc:
                    reason = str(exc)
                    if engine_proof is not None:
                        engine_proof = {
                            "status": "rejected",
                            "unavailable_reason": reason,
                            "rejected_candidate": engine_proof,
                        }
                    if cost is not None:
                        cost = replace(
                            cost,
                            compute_type=None,
                            compute_components=(
                                ComputeComponent(
                                    cost.useful_flops,
                                    None,
                                    missing_reason=f"rejected engine proof: {exc}",
                                ),
                            ),
                        )
            row = {
                "iter_id": op.iter_id,
                "layer_id": op.layer_id,
                "occurrence": op.occurrence,
                "inner_id": op.inner_id,
                "cost": asdict(cost) if cost is not None else None,
                "missing_reason": reason,
                "engine_proof": engine_proof,
            }
            rows.append(row)
            groups.setdefault((op.iter_id, op.layer_id, op.occurrence), []).append(row)
        layers = []
        for (iter_id, layer_id, occurrence), entries in groups.items():
            covered = [e["cost"] for e in entries if e["cost"] is not None]
            sums = {
                f: (
                    sum(c[f] for c in covered)
                    if all(c[f] is not None for c in covered)
                    else None
                )
                for f in (
                    "useful_flops",
                    "executed_flops",
                    "logical_read_bytes",
                    "logical_write_bytes",
                )
            }
            layers.append(
                {
                    "iter_id": iter_id,
                    "layer_id": layer_id,
                    "occurrence": occurrence,
                    "model_name": layer_models.get((iter_id, layer_id, occurrence)),
                    "op_count": len(entries),
                    "covered_op_count": len(covered),
                    "covered_cost": sums,
                    "complete_cost": sums if len(covered) == len(entries) else None,
                    "mfu": None,
                    "estimated_mbu": None,
                    "utilization_missing_reason": "device timing and matched hardware peaks unavailable",
                }
            )
        return {
            "coverage_scope": "opted_in_registered_calls",
            "ops": rows,
            "layers": layers,
        }
