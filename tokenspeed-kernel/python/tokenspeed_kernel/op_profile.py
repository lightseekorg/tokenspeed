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
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from functools import lru_cache, wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator, Protocol
from urllib.parse import quote

import torch

if TYPE_CHECKING:
    from tokenspeed_kernel.profile_costs import CollectiveTraffic
    from tokenspeed_kernel.registry import KernelSpec


PROFILE_METADATA_COPY_LABEL = "Profiler integer metadata D2H"


@dataclass
class _IntegerSnapshot:
    target: dict[str, tuple[int, ...] | None]
    name: str
    host: torch.Tensor

    def resolve(self) -> None:
        self.target[self.name] = tuple(self.host.tolist())


class ProfileObserver(Protocol):
    """Capture scopes and bounded integer metadata without choosing execution."""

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
        for index, item in enumerate(value):
            _describe(item, f"{path}[{index}]", result, storage)
    elif isinstance(value, dict):
        for key, item in value.items():
            _describe(item, f"{path}[{key!r}]", result)
    elif is_dataclass(value) and not isinstance(value, type):
        for item in fields(value):
            _describe(getattr(value, item.name), f"{path}.{item.name}", result)


def _snapshot_selection(
    observer: ProfileObserver | ProfileSession, producer, target, inputs, name
):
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
    matmul = torch.backends.cuda.matmul
    for name in (
        "allow_tf32",
        "allow_fp16_reduced_precision_reduction",
        "allow_bf16_reduced_precision_reduction",
        "allow_fp16_accumulation",
    ):
        metadata[f"torch_matmul_{name}"] = getattr(matmul, name, None)
    metadata.update(
        torch_version=str(torch.__version__),
        torch_cuda_version=torch.version.cuda,
        torch_git_version=torch.version.git_version,
        torch_float32_matmul_precision=torch.get_float32_matmul_precision(),
        torch_preferred_blas_library=str(torch.backends.cuda.preferred_blas_library()),
        profile_argument_names=tuple(arguments),
        profile_none_arguments=tuple(
            name for name, value in arguments.items() if value is None
        ),
        profile_tensor_arguments=tuple(
            name for name, value in arguments.items() if isinstance(value, torch.Tensor)
        ),
    )
    for name, value in arguments.items():
        if type(value) in (bool, int, float, str) or isinstance(value, torch.dtype):
            metadata[f"profile_argument_{name}"] = (
                str(value) if isinstance(value, torch.dtype) else value
            )


@dataclass(frozen=True)
class OpProfile:
    """Opt in a function; scalar_args retains named host values for cost rules.

    Values must be JSON scalars or tuples of scalars, never device tensors.
    Multi-valued traits automatically capture same-named host arguments.
    Explicit scalar/tensor/integer paths may traverse declared object storage,
    dictionaries and NamedTuple fields; properties are never evaluated.
    integer_tensor_args snapshots contiguous 1-D/2-D int32/int64 metadata up to
    integer_tensor_max_elements per argument. Matrices use a flat alias view
    without copying. The active observer also enforces its total byte budget.
    The active observer owns snapshot ordering: CUDA graphs retain D2D copies
    per replay, never capture-time CPU values. Torch eager snapshots CUDA
    integers asynchronously. tensor_args records descriptions of explicit paths.
    metadata_preparer is an implementation-owned callback receiving bound
    arguments. It runs with metadata recording active, before the Op timing
    range and before numerical execution, so selection/copy overhead is excluded
    from eager Op GPU projections. It adds no arguments to the profiled function.
    cost_rule=None records metadata only.
    """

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


@dataclass(frozen=True)
class LayerRecord:
    iter_id: int
    layer_id: int | None
    occurrence: int
    cpu_start_ns: int
    cpu_duration_ns: int
    error: str | None
    trace_label: str


@dataclass(frozen=True)
class _Context:
    session: ProfileSession
    iter_id: int
    layer_id: int | None
    occurrence: int | None
    metadata: dict[str, Any] | None = None


_current: ContextVar[_Context | None] = ContextVar("op_profile_context", default=None)
_recording_inputs: ContextVar[dict | None] = ContextVar("profile_inputs", default=None)
_recording_values: ContextVar[dict | None] = ContextVar("profile_values", default=None)

_recording_op: ContextVar[dict[str, Any] | None] = ContextVar(
    "op_profile_recording_op", default=None
)


def current_op_metadata() -> dict[str, Any] | None:
    """Return the active op's host metadata, or None when not collecting.

    Existing dispatchers may record their actual branch/group here. Write only
    JSON scalars or tuples of scalars; never read device tensors for metadata.
    """
    return _recording_op.get()


def profile_session_active() -> bool:
    """Whether this thread/context is inside a collected iteration window."""
    return _current.get() is not None


@lru_cache(maxsize=128)
def _profile_source_digest(path: str, modified_ns: int, size: int) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _profile_source(implementation: Callable) -> tuple[str | None, str | None]:
    try:
        path = inspect.getsourcefile(implementation)
        if path is not None:
            status = Path(path).stat()
            return path, _profile_source_digest(
                path, status.st_mtime_ns, status.st_size
            )
    except (OSError, TypeError):
        pass
    return None, None


@dataclass(frozen=True)
class _ImplementationEngineContract:
    implementation: Callable
    compute_type: str
    contract_id: str


def profile_engine_contract(*, compute_type: str, contract_id: str) -> Callable:
    """Declare an implementation-owned compute contract without wrapping it.

    This is a source assertion about the declared implementation, not engine
    detection. A replacement must supply its own reviewed declaration; copying
    function attributes with functools.wraps does not transfer the contract.
    """
    if (
        not isinstance(compute_type, str)
        or not compute_type.endswith(("_simt", "_tensor"))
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
    """Resolve a declaration only when it belongs to this exact callable."""
    contract = getattr(implementation, "_tokenspeed_profile_engine_contract", None)
    if (
        not isinstance(contract, _ImplementationEngineContract)
        or contract.implementation is not implementation
        or not isinstance(contract.compute_type, str)
        or not contract.compute_type.endswith(("_simt", "_tensor"))
        or not isinstance(contract.contract_id, str)
        or not contract.contract_id
    ):
        return None
    return contract.compute_type, contract.contract_id


def record_selected_kernel(
    name: str, solution: str, *, implementation: Callable
) -> None:
    """Attach the actual leaf and its implementation-owned proof to this op.

    Ordered tuples retain every dispatch, including repeated leaves. A single
    engine summary is available only for one leaf with a reviewed declaration;
    multiple leaves need a separate FLOP partition and remain unnormalized.
    Reserved selected_* fields never replace a caller's compute_type argument.
    Outside collection this does nothing and never changes execution selection.
    """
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
    contract = _implementation_engine_contract(implementation)
    compute_type, engine_contract_id = (
        contract if contract is not None else (None, None)
    )
    source_path, source_sha256 = _profile_source(implementation)
    for key, value in (
        ("selected_kernel_names", name),
        ("selected_solutions", solution),
        ("selected_compute_types", compute_type),
        ("selected_engine_contract_ids", engine_contract_id),
        ("selected_source_paths", source_path),
        ("selected_source_sha256s", source_sha256),
    ):
        metadata[key] = (*metadata.get(key, ()), value)
    single = len(metadata["selected_kernel_names"]) == 1
    metadata["selected_kernel_name"] = name if single else None
    metadata["selected_solution"] = solution if single else None
    metadata["selected_compute_type"] = compute_type if single else None
    metadata["selected_engine_contract_id"] = engine_contract_id if single else None


class ProfileSession:
    """Collect host metadata within explicit, synchronous iteration windows.

    Args:
        run_id: Artifact namespace.
        model_id: Model identity, including target/draft role when applicable.
        rank: Global process rank.
        backend: Explicit scope backend: none, nvtx or torch. Collectors are external.
    """

    def __init__(self, *, run_id: str, model_id: str, rank: int, backend: str) -> None:
        if backend not in {"none", "nvtx", "torch"}:
            raise ValueError(f"Unsupported recording backend: {backend}")
        self.backend = backend
        self.run_id = run_id
        self.model_id = model_id
        self.rank = rank
        self.ops: list[OpRecord] = []
        self.layers: list[LayerRecord] = []
        self._identities: dict[int, tuple[object, int]] = {}
        self._iterations: set[int] = set()
        self._active = False
        self._counts: dict[tuple[int, int | None], int] = {}
        self._occurrences: dict[tuple[int, int], int] = {}
        self._timeline: ProfileObserver | None = None
        self._pending: list[_IntegerSnapshot] = []
        self._copy_streams: set[torch.cuda.Stream] = set()

    @staticmethod
    def current() -> ProfileSession | None:
        """The active session in this execution context, or None."""
        context = _current.get()
        return context.session if context is not None else None

    def record_func(self, label: str, *, display_name: str | None = None):
        """Annotate an identity; native NVTX may display a shorter name.

        Omitting display_name displays the full identity. Collector lifetime
        stays external; this method does not measure GPU time.
        """
        if self._timeline is not None:
            return self._timeline.record_func(
                label, display_name=label if display_name is None else display_name
            )
        if self.backend == "nvtx":
            return torch.cuda.nvtx.range(label)
        if self.backend == "torch":
            return torch.profiler.record_function(label)
        return nullcontext()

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
        """Return a stable serialized identity shared by metadata and trace events."""
        # Kineto rewrites quotes in event names; encode names so both backends
        # preserve exactly the identity stored in our metadata.
        identity = "ts.profile/" + "/".join(
            quote(str(value), safe="")
            for value in (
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
        readable_name = quote(name, safe="._")
        scope = f"layer={layer_id}"
        scope += f" | op={readable_name}" if level == "op" else f" | {readable_name}"
        call = inner_id if level == "op" else occurrence
        return f"{scope} | rank={self.rank} iter={iter_id} call={call} | {identity}"

    def bind_layer(self, instance: object, *, layer_id: int | None) -> None:
        """Bind an instance to its declared global layer number; return None."""
        if self._active:
            raise RuntimeError("Bind layer identities before recording")
        if layer_id is not None and layer_id < 0:
            raise ValueError("layer_id must be nonnegative")
        self._identities[id(instance)] = (instance, layer_id)

    def is_bound(self, instance: object) -> bool:
        """Whether this session has an explicit identity for the instance."""
        return id(instance) in self._identities

    @contextmanager
    def observe(self, observer: ProfileObserver) -> Iterator[None]:
        """Attach one scope/metadata observer outside iteration windows."""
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
        """Whether this exact observer owns the session's current collection."""
        return self._timeline is observer

    def snapshot_integer_values(
        self, source: torch.Tensor, target: dict, name: str
    ) -> None:
        if self._timeline is not None:
            self._timeline.snapshot_integer_values(source, target, name)
        elif source.device.type == "cpu":
            target[name] = tuple(source.tolist())
        elif self.backend == "torch" and source.is_cuda:
            # Snapshot before the op can reuse its input. Wait only at report time.
            stream = torch.cuda.current_stream(source.device)
            with torch.profiler.record_function(PROFILE_METADATA_COPY_LABEL):
                host = torch.empty_like(source, device="cpu", pin_memory=True)
                host.copy_(source, non_blocking=True)
                source.record_stream(stream)
            self._pending.append(_IntegerSnapshot(target, name, host))
            self._copy_streams.add(stream)

    @contextmanager
    def batch_metadata(self, metadata: dict[str, Any]) -> Iterator[None]:
        """Scope live batch geometry to one forward within an eager step."""
        context = _current.get()
        if context is None or context.session is not self:
            raise RuntimeError("Batch metadata requires an active iteration")
        token = _current.set(replace(context, metadata=metadata))
        try:
            yield
        finally:
            _current.reset(token)

    @contextmanager
    def layer(
        self, instance: object, *, name: str, display_name: str
    ) -> Iterator[None]:
        """Record a bound module/method scope using the active iteration."""
        context = _current.get()
        if context is None or context.session is not self:
            yield
            return
        identity = self._identities.get(id(instance))
        if identity is None:
            raise ValueError("Bind the layer instance before recording")
        layer_id = identity[1]
        key = (context.iter_id, layer_id)
        occurrence = self._occurrences.get(key, 0)
        self._occurrences[key] = occurrence + 1
        token = _current.set(
            _Context(self, context.iter_id, layer_id, occurrence, context.metadata)
        )
        label = self.trace_label(
            level="layer",
            name=name,
            iter_id=context.iter_id,
            layer_id=layer_id,
            occurrence=occurrence,
            inner_id=None,
        )
        start = time.perf_counter_ns()
        error = None
        try:
            with self.record_func(label, display_name=display_name):
                yield
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            _current.reset(token)
            self.layers.append(
                LayerRecord(
                    context.iter_id,
                    layer_id,
                    occurrence,
                    start,
                    time.perf_counter_ns() - start,
                    error,
                    label,
                )
            )

    @contextmanager
    def watch_module(
        self, module: torch.nn.Module, *, layer_id: int | None, name: str
    ) -> Iterator[None]:
        """Observe a module through standard PyTorch hooks, preserving its forward.

        Hooks are active only for this session's iterations and removed on exit;
        captured graph replay contains no Python module hooks.
        """
        self.bind_layer(module, layer_id=layer_id)
        if getattr(module.forward, "_tokenspeed_profiled_layer", False):
            yield
            return
        stack = []

        def before(instance, args):
            context = _current.get()
            if context is not None and context.session is self:
                scope = self.layer(instance, name=name, display_name=name)
                scope.__enter__()
                stack.append(scope)

        def after(instance, args, output):
            if stack:
                stack.pop().__exit__(*sys.exc_info())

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
                error = sys.exc_info()
                while stack:
                    stack.pop().__exit__(*error)
                if error[0] is None:
                    raise RuntimeError("Unclosed module profiling scopes")

    @contextmanager
    def iteration(
        self, *, iter_id: int, metadata: dict[str, Any] | None = None
    ) -> Iterator[None]:
        """Record one eager iteration; IDs must be unique within this session."""
        if self._active or _current.get() is not None:
            raise RuntimeError("Nested or concurrent session windows are unsupported")
        if iter_id in self._iterations:
            raise ValueError(f"Iteration {iter_id} was already recorded")
        self._iterations.add(iter_id)
        self._active = True
        token = _current.set(_Context(self, iter_id, None, None, metadata))
        try:
            yield
        finally:
            _current.reset(token)
            self._active = False

    def report(self, *, costs: CostRegistry) -> dict[str, Any]:
        """Return collected metadata and costs without retaining tensor storage."""
        for stream in self._copy_streams:
            stream.synchronize()
        for snapshot in self._pending:
            snapshot.resolve()
        self._pending.clear()
        self._copy_streams.clear()
        return {
            "schema_version": 1,
            "run_id": self.run_id,
            "model_id": self.model_id,
            "rank": self.rank,
            "timing_kind": "cpu_scope",
            "backend": self.backend,
            "execution_mode": "eager",
            "ops": [asdict(record) for record in self.ops],
            "layers": [asdict(record) for record in self.layers],
            "analysis": costs.analyze(self),
        }

    def export(self, path: str | Path, *, costs: CostRegistry) -> None:
        """Write metadata and offline op/layer costs to JSON; return None."""
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.report(costs=costs), indent=2) + "\n")


def profiled(*, level: str) -> Callable:
    """Decorate a synchronous layer method, preserving its result and signature.

    Args:
        level: Must be 'layer' in this initial implementation.
    Returns:
        A decorator using the active session's explicit instance identity map.
    """
    if level != "layer":
        raise ValueError("Only layer profiling is implemented")

    def decorate(fn: Callable) -> Callable:
        if inspect.iscoroutinefunction(fn) or inspect.isgeneratorfunction(fn):
            raise TypeError("Profiling requires a synchronous function")

        @wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            context = _current.get()
            if context is None:
                return fn(*args, **kwargs)
            session = context.session
            instance = args[0] if args else kwargs.get("self")
            with session.layer(
                instance,
                name=f"{type(instance).__name__}.{fn.__name__}",
                display_name=f"L{session._identities.get(id(instance), (None, None))[1]}",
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
            fields = vars(value)
            if piece in fields:
                value = fields[piece]
            else:
                value = next(
                    (
                        fields[registry][piece]
                        for registry in ("_parameters", "_buffers", "_modules")
                        if piece in fields.get(registry, {})
                    ),
                    None,
                )
        else:
            try:
                value = vars(value).get(piece)
            except TypeError:
                return None
    return value


def wrap_op_for_profiling(
    fn: Callable, *, spec: KernelSpec, profile: OpProfile
) -> Callable:
    """Collect an existing synchronous function without changing its dispatch.

    Kernel registration uses this same wrapper. Direct bindings use spec only
    for profiling identity and do not add entries to the kernel registry.
    """
    if (
        not inspect.isfunction(fn)
        or inspect.iscoroutinefunction(fn)
        or inspect.isgeneratorfunction(fn)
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
    if any(name.split(".", 1)[0] not in signature.parameters for name in metadata_args):
        raise ValueError("Profile metadata arguments must name function parameters")
    if len(metadata_args) != len(set(metadata_args)):
        raise ValueError("Profile metadata arguments must be distinct")
    op_name = f"{spec.family}.{spec.mode}"
    # A singleton trait fixes the format; multiple values only describe support.
    static_traits = {}
    for name, values in spec.traits.items():
        if len(values) == 1:
            (value,) = values
            if type(value) in (type(None), bool, int, float, str):
                static_traits[name] = value

    @wraps(fn)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        context = _current.get()
        if context is None or _recording_op.get() is not None:
            return fn(*args, **kwargs)
        session = context.session
        inputs: dict[str, TensorDescription] = {}
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        input_storage = {}
        for key, value in bound.arguments.items():
            _describe(value, key, inputs, input_storage)
        for name in profile.tensor_args:
            _describe(_profile_argument(bound.arguments, name), name, inputs)
        scalar_args = dict(context.metadata or {})
        source_path, source_sha256 = _profile_source(fn)
        scalar_args.update(
            profile_source_path=source_path,
            profile_source_sha256=source_sha256,
            profile_rank=session.rank,
        )
        _record_torch_execution_context(bound.arguments, scalar_args)
        tensor_values = {}
        if metadata_args:
            for name in scalar_names:
                value = _profile_argument(bound.arguments, name)
                values = value if isinstance(value, tuple) else (value,)
                if any(
                    type(item) not in (type(None), bool, int, float, str)
                    for item in values
                ):
                    if name in profile.scalar_args:
                        raise TypeError(
                            f"Profile argument {name} must contain host scalars"
                        )
                    continue
                scalar_args[name] = value
        counter_key = (context.iter_id, context.layer_id)
        inner_id = session._counts.get(counter_key, 0)
        session._counts[counter_key] = inner_id + 1
        outputs: dict[str, TensorDescription] = {}
        autocast_enabled = torch.is_autocast_enabled(
            "cuda"
        ) or torch.is_autocast_enabled("cpu")
        error = None
        start = time.perf_counter_ns()
        label = session.trace_label(
            level="op",
            name=op_name,
            iter_id=context.iter_id,
            layer_id=context.layer_id,
            occurrence=context.occurrence,
            inner_id=inner_id,
        )
        token = _recording_op.set(scalar_args)
        input_token = _recording_inputs.set(inputs)
        values_token = _recording_values.set(tensor_values)
        try:
            if spec.solution:
                record_selected_kernel(spec.name, spec.solution, implementation=fn)
            for name in profile.integer_tensor_args:
                value = _profile_argument(bound.arguments, name)
                _describe(value, name, inputs)
                tensor_values[name] = None
                # These are bounded metadata vectors, never activations or
                # weights. Unsupported arguments leave a missing-cost reason.
                if (
                    isinstance(value, torch.Tensor)
                    and 1 <= value.ndim <= 2
                    and value.dtype in (torch.int32, torch.int64)
                    and value.is_contiguous()
                    and value.numel() <= profile.integer_tensor_max_elements
                ):
                    session.snapshot_integer_values(value.view(-1), tensor_values, name)

            if profile.metadata_preparer is not None:
                profile.metadata_preparer(bound.arguments)
            start = time.perf_counter_ns()
            with session.record_func(label, display_name=op_name):
                result = fn(*args, **kwargs)
        except BaseException as exc:
            error = type(exc).__name__
            raise
        else:
            output_storage = {}
            _describe(result, "return", outputs, output_storage)
            scalar_args["output_aliases"] = tuple(
                f"{out_name}={in_name}"
                for out_name, output in output_storage.items()
                for in_name, source in input_storage.items()
                if output == source
            )
            return result
        finally:
            _recording_op.reset(token)
            _recording_inputs.reset(input_token)
            _recording_values.reset(values_token)
            session.ops.append(
                OpRecord(
                    iter_id=context.iter_id,
                    layer_id=context.layer_id,
                    occurrence=context.occurrence,
                    inner_id=inner_id,
                    op_name=op_name,
                    implementation=spec.name,
                    cost_rule=profile.cost_rule,
                    inputs=inputs,
                    outputs=outputs,
                    cpu_start_ns=start,
                    cpu_duration_ns=time.perf_counter_ns() - start,
                    error=error,
                    trace_label=label,
                    autocast_enabled=autocast_enabled,
                    scalar_args=scalar_args,
                    tensor_values=tensor_values,
                    static_traits=static_traits,
                )
            )

    return wrapped


@dataclass(frozen=True)
class ComputeComponent:
    """A disjoint useful-FLOP partition; None preserves an unresolved engine."""

    useful_flops: int
    compute_type: str | None
    contract_id: str | None = None
    missing_reason: str | None = None

    def __post_init__(self) -> None:
        if type(self.useful_flops) is not int or self.useful_flops < 0:
            raise ValueError("Component FLOPs must be nonnegative integers")
        if self.compute_type is not None and (
            not isinstance(self.compute_type, str)
            or not self.compute_type.endswith(("_simt", "_tensor"))
        ):
            raise ValueError("Component type must identify precision and engine")


def record_integer_selection(name: str, producer: Callable[[], torch.Tensor]) -> None:
    """Capture a bounded device selection through the existing observer slab.

    The observer owns the producer's CUDA-node difference and snapshot lifetime.
    Torch eager uses the same deferred snapshot path as integer arguments.
    """
    context = _current.get()
    values, inputs = _recording_values.get(), _recording_inputs.get()
    if context is None or values is None or inputs is None:
        return
    values[name] = None
    observer = context.session._timeline
    if observer is not None:
        observer.snapshot_integer_selection(producer, values, inputs, name)
    elif context.session.backend == "torch":
        _snapshot_selection(context.session, producer, values, inputs, name)


def profile_function(
    family: str, name: str, *, profile: OpProfile, implementation: str | None = None
) -> Callable:
    """Observe a source facade without registering or changing its execution."""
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


def record_compiled_kernel(compiled: Any, *, contract_id: str) -> None:
    """Retain the actual launch-returned Triton artifact during collection only.

    No device queries or synchronization. PTX is evidence about this compiled
    launch, never a filename/cache candidate. Providers apply source/dtype guards.
    """
    metadata = current_op_metadata()
    if metadata is None or compiled is None:
        return
    asm = getattr(compiled, "asm", {})
    ptx, ttir = asm.get("ptx", ""), asm.get("ttir", "")
    if not isinstance(ptx, str) or not isinstance(ttir, str):
        return
    metadata["compiled_contract_id"] = contract_id
    metadata["compiled_kernel_hash"] = str(getattr(compiled, "hash", ""))
    for key, value in (("ptx", ptx), ("ttir", ttir)):
        metadata[f"compiled_{key}_sha256"] = hashlib.sha256(value.encode()).hexdigest()
    cubin = asm.get("cubin")
    if isinstance(cubin, bytes):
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
    metadata["compiled_bf16_mul_fp32_add"] = bool(
        "mul.bf16x2" in ptx
        and "add.f32" in ptx
        and "fma.rn.bf16" not in ptx
        and "fma.rn.f32" not in ptx
    )


def record_torch_bf16_add(
    output: torch.Tensor, shared: torch.Tensor, result: torch.Tensor
) -> None:
    """Record the source branch; the offline binder owns artifact proof."""
    metadata = current_op_metadata()
    if metadata is not None:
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
    # Cost-rule normalization key, not a measurement of executed instructions.
    compute_type: str | None = None
    communication: CollectiveTraffic | None = None
    # Omission keeps the legacy whole-op compute_type contract.
    compute_components: tuple[ComputeComponent, ...] | None = None
    host_mapped_read_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.compute_components is not None:
            if any(
                not isinstance(item, ComputeComponent)
                for item in self.compute_components
            ):
                raise ValueError("Expected ComputeComponent entries")
            if (
                sum(item.useful_flops for item in self.compute_components)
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

    def register(self, name: str, rule: Callable[[OpRecord], OpCost]) -> None:
        """Register a named rule; reject duplicate names."""
        if name in self._rules:
            raise ValueError(f"Duplicate cost rule: {name}")
        self._rules[name] = rule

    def register_engine_resolver(
        self, resolver: Callable[[OpRecord, OpCost, dict], dict | None]
    ) -> None:
        """Install one trusted offline provider; captures never choose code."""
        if self._engine_resolver is not None:
            raise ValueError("Selected-engine resolver already registered")
        self._engine_resolver = resolver

    def analyze_recorded(
        self, report: dict, *, engine_context: dict[str, dict] | None = None
    ) -> dict:
        """Apply offline rules to serialized OpRecords with their actual metadata."""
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
                            **value,
                            "shape": tuple(value["shape"]),
                            "stride": tuple(value["stride"]),
                        }
                    )
                    for name, value in op[key].items()
                }
            # ranks is a declared collective tuple, serialized as a JSON array.
            # Do not recursively reinterpret arbitrary host metadata.
            if isinstance(op.get("scalar_args", {}).get("ranks"), list):
                op["scalar_args"] = {
                    **op["scalar_args"],
                    "ranks": tuple(op["scalar_args"]["ranks"]),
                }
            session.ops.append(OpRecord(**op))
        session.layers = [LayerRecord(**item) for item in report["layers"]]
        return self.analyze(session, engine_context=engine_context)

    def analyze(
        self, session: ProfileSession, *, engine_context: dict[str, dict] | None = None
    ) -> dict[str, Any]:
        """Return per-op costs and per-layer sums with explicit coverage.

        CPU scopes cannot provide device MFU/MBU denominators. These metrics
        remain unavailable without device timing and matching hardware peaks.
        """
        rows = []
        groups: dict[tuple[int, int | None], list[dict[str, Any]]] = {}
        for op in session.ops:
            rule = self._rules.get(op.cost_rule) if op.cost_rule is not None else None
            cost = None
            reason = None
            engine_proof = None
            if op.error is not None:
                reason = f"op failed: {op.error}"
            elif rule is None:
                reason = "cost rule unavailable"
            else:
                try:
                    cost = rule(op)
                    context = (engine_context or {}).get(op.trace_label)
                    eager = (
                        context is not None
                        and context.get("attribution_mode")
                        == "eager_nvtx_gpu_projection"
                    )
                    proof = None
                    if self._engine_resolver is not None and context is not None:
                        proof = self._engine_resolver(op, cost, context)
                    if (
                        eager
                        and cost.useful_flops
                        and (
                            proof is None
                            or "unavailable_reason" not in proof
                            and (
                                not context.get("complete_join")
                                or proof.get("status") != "bound"
                            )
                        )
                    ):
                        proof = {
                            "status": "unavailable",
                            "attribution_mode": context["attribution_mode"],
                            "scope_identity": context["scope_identity"],
                            "unavailable_reason": context.get("incomplete_join_reason")
                            or "eager native compute engine proof unavailable",
                        }
                    engine_proof = proof
                    if proof is not None and "unavailable_reason" in proof:
                        cost = replace(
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
                    elif proof is not None:
                        components = tuple(
                            ComputeComponent(**item) for item in proof["components"]
                        )
                        if eager and any(
                            item.useful_flops
                            and item.compute_type is not None
                            and not item.contract_id
                            for item in components
                        ):
                            raise ValueError(
                                "Eager engine proof needs a reviewed component contract ID"
                            )
                        known = {}
                        for item in cost.compute_components or ():
                            if item.compute_type is not None:
                                known[item.compute_type] = (
                                    known.get(item.compute_type, 0) + item.useful_flops
                                )
                        if (
                            cost.compute_components is None
                            and cost.compute_type is not None
                        ):
                            known[cost.compute_type] = (
                                known.get(cost.compute_type, 0) + cost.useful_flops
                            )
                        proposed = {}
                        for item in components:
                            proposed[item.compute_type] = (
                                proposed.get(item.compute_type, 0) + item.useful_flops
                            )
                        if any(
                            proposed.get(key, 0) < amount
                            for key, amount in known.items()
                        ):
                            raise ValueError(
                                "Selected-engine evidence conflicts with the existing source contract"
                            )
                        cost = replace(
                            cost, compute_type=None, compute_components=components
                        )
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
                "inner_id": op.inner_id,
                "cost": asdict(cost) if cost is not None else None,
                "missing_reason": reason,
                "engine_proof": engine_proof,
            }
            rows.append(row)
            groups.setdefault((op.iter_id, op.layer_id), []).append(row)
        layers = []
        for (iter_id, layer_id), entries in groups.items():
            covered = [entry["cost"] for entry in entries if entry["cost"] is not None]
            sums = {
                field: (
                    sum(cost[field] for cost in covered)
                    if all(cost[field] is not None for cost in covered)
                    else None
                )
                for field in (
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
