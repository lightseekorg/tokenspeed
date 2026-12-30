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

import logging
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from enum import IntEnum
from functools import partial
from threading import Condition, get_ident
from types import FrameType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

    from tokenspeed_kernel.op_profile import OpProfile
    from tokenspeed_kernel.selection import SelectedKernel

from tokenspeed_kernel.import_ref import FactoryRef, ImportRef, resolve_callable
from tokenspeed_kernel.platform import CapabilityRequirement, PlatformInfo
from tokenspeed_kernel.signature import FormatSignature

logger = logging.getLogger(__name__)

__all__ = [
    "KernelSpec",
    "KernelMethod",
    "KernelRegistry",
    "Priority",
    "RegistrySnapshot",
    "load_builtin_kernels",
    "register_kernel",
    "describe_kernel",
    "priority_band_name",
]


def _is_deferred_ref(impl: Any) -> bool:
    if isinstance(impl, (ImportRef, FactoryRef)):
        return True
    if isinstance(impl, partial):
        return _is_deferred_ref(impl.func)
    return False


def _is_builtin_registration(spec: KernelSpec, impl: Callable) -> bool:
    prefix = f"{__package__}."
    if spec.registration_module:
        return spec.registration_module.startswith(prefix)
    module = getattr(impl, "__module__", "")
    return isinstance(module, str) and module.startswith(prefix)


def _apply_profiling(
    spec: KernelSpec, impl: Callable, profile: OpProfile | None
) -> Callable:
    from tokenspeed_kernel.op_profile import (
        default_engine_contract,
        default_op_profile,
        profile_engine_contract,
        wrap_op_for_profiling,
    )

    is_builtin = _is_builtin_registration(spec, impl)
    if is_builtin and not isinstance(impl, type):
        contract = default_engine_contract(spec)
        if contract is not None:
            impl = profile_engine_contract(
                compute_type=contract[0], contract_id=contract[1]
            )(impl)
    resolved_profile = (
        profile
        if profile is not None
        else (
            default_op_profile(spec)
            if is_builtin and not isinstance(impl, type)
            else None
        )
    )
    if resolved_profile is not None:
        impl = wrap_op_for_profiling(
            impl,
            spec=spec,
            profile=resolved_profile,
            use_builtin_contract=is_builtin,
        )
    return impl


def _normalize_roles(roles: str | Iterable[str]) -> tuple[str, ...]:
    if isinstance(roles, str):
        role_names = (roles,)
    else:
        role_names = tuple(roles)
    if not role_names:
        raise ValueError("at least one dtype filter role is required")
    return role_names


def _validate_weight_preprocessor(
    weight_preprocessor: Callable | tuple[tuple[str, ...], Callable] | None,
) -> Callable | tuple[tuple[str, ...], Callable] | None:
    if weight_preprocessor is not None:
        fn = (
            weight_preprocessor[1]
            if isinstance(weight_preprocessor, tuple)
            else weight_preprocessor
        )
        if not callable(fn):
            raise TypeError("weight preprocessor must be callable")
    return weight_preprocessor


def _callable_name(fn: Callable) -> str:
    return getattr(fn, "__name__", repr(fn))


# Hard upper bound on priority values; selection scoring clamps to this range.
_PRIORITY_MAX = 20


class Priority(IntEnum):
    """Selection-priority bands for registered kernels.

    Priority is the tiebreaker among kernels that already match the request's
    capability and trait gates. A kernel that does not satisfy the platform's
    capability requirement is filtered out before priority is consulted.

    Bands group kernels by their portability/performance contract so that an
    out-of-tree plugin author can predict what offset they need to win without
    auditing every in-tree registration. Use band members directly, or add a
    small intra-band offset for relative preference within the band:

        priority=Priority.PERFORMANT       # band start (8)
        priority=Priority.PERFORMANT + 2   # +2 within the band (10)

    Band layout (each occupies a contiguous range of ints in [0, 20).
    ints in 1..3 are unused — that range previously held a separate FALLBACK
    band that was folded into PORTABLE):

    +--------------+--------+----------------------------------------------------+
    | Band         | Range  | When to use                                        |
    +==============+========+====================================================+
    | REFERENCE    |    0   | Correctness reference. Never auto-selected when a  |
    |              |        | real implementation is available; useful as a      |
    |              |        | numeric ground truth in tests.                     |
    +--------------+--------+----------------------------------------------------+
    | PORTABLE     |  4..7  | In-tree generic implementation with no arch or     |
    |              |        | shape gating beyond the family contract — e.g.     |
    |              |        | default Triton, or PyTorch reference patsh used as |
    |              |        | last-resort coverage.                              |
    +--------------+--------+----------------------------------------------------+
    | PERFORMANT   | 8..11  | In-tree generally optimized kernel, covering a     |
    |              |        | broad arch range — e.g. optimizied Triton for      |
    |              |        | Hopper+. The default winner on supported vendor.   |
    +--------------+--------+----------------------------------------------------+
    | SPECIALIZED  | 12..15 | In-tree highly optimized kernel, narrowly gated on |
    |              |        | arch + shape, e.g., Gluon/CuTe DSL fp8 attention   |
    |              |        | for Blackwell with specific head_dim.              |
    +--------------+--------+----------------------------------------------------+
    | PLUGIN       | 16..19 | Reserved for out-of-tree plugins to override the   |
    |              |        | in-tree default. In-tree kernels should not use    |
    |              |        | this band so plugins always have headroom.         |
    +--------------+--------+----------------------------------------------------+

    Notes:

    * Keep offsets within the band's width — band+offset returns a plain int,
      so crossing into the next band cannot be flagged.
    * Pick the lowest band that fits. Inflating a kernel's band to win on one
      platform makes it win everywhere it isn't actually specialized.
    """

    REFERENCE = 0
    PORTABLE = 4
    PERFORMANT = 8
    SPECIALIZED = 12
    PLUGIN = 16


def _band_for(value: int) -> Priority:
    """Return the band that contains ``value`` (the largest band start ≤ value)."""
    return max((b for b in Priority if int(b) <= value), key=int)


def priority_band_name(value: int) -> str:
    """Spell a priority as its band plus offset: ``PORTABLE``, ``SPECIALIZED+1``."""
    band = _band_for(value)
    offset = int(value) - int(band)
    return band.name if offset == 0 else f"{band.name}+{offset}"


def _validate_priority(value: int | Priority) -> int:
    """Validate a priority value and return it as a plain ``int``.

    Accepts a :class:`Priority` band, a band plus offset (e.g.
    ``Priority.PERFORMANT + 2``), or a raw int. Raises ``ValueError`` if the
    final value falls outside ``[0, 20)``.
    """
    ivalue = int(value)
    if not 0 <= ivalue < _PRIORITY_MAX:
        bands = ", ".join(f"{b.name}={int(b)}" for b in Priority)
        raise ValueError(
            f"priority must be in [0, {_PRIORITY_MAX}), got {ivalue}. "
            f"Use a Priority band ({bands}) optionally with a small +offset."
        )
    return ivalue


@dataclass(frozen=True)
class KernelSpec:
    """Declared kernel capabilities and initialization callbacks.

    availability probes optional provider support during selection.
    traits_factory supplies SDK-derived deployment limits before matching.
    prepare_implementation activates the selected provider before resolving it.
    registration_module identifies the declaration owner for import-order-safe
    overrides. None of these callbacks runs just to list declarations.
    """

    # Identity
    name: str  # Unique name, e.g., "flashinfer_decode_sm90"
    family: str  # "attention", "gemm", "moe", etc.
    mode: str  # "decode", "mm", "experts", etc.
    features: frozenset[str] = (
        frozenset()
    )  # Orthogonal features, e.g., {"paged", "mla"}
    solution: str = ""  # "triton", "flashinfer", "cutlass", "torch", etc.

    # Capabilities
    capability: CapabilityRequirement = field(default_factory=CapabilityRequirement)
    format_signatures: frozenset[FormatSignature] = frozenset()
    # Op-specific traits, e.g. {"head_dim": frozenset({64, 128, 256}), "persistent": frozenset({True})}
    traits: dict[str, frozenset[Any]] = field(default_factory=dict)

    # Selection metadata
    # Higher = preferred. See :class:`Priority` for the band layout. The default
    # places unannotated kernels in PERFORMANT so they win against PORTABLE but
    # lose to SPECIALIZED. Selection scoring clamps out-of-range values.
    priority: int = int(Priority.PERFORMANT) + 2
    weight_preprocessor: Callable | tuple[tuple[str, ...], Callable] | None = None
    availability: Callable[[], bool] | None = None
    prepare_implementation: Callable[[], None] | None = None
    # A plugin can register an implementation imported from the host.
    registration_module: str = field(default="", compare=False, repr=False)
    traits_factory: Callable[[], dict[str, frozenset[Any]]] | None = None
    # Module whose top-level code replays this declaration on reload. Plugin
    # activation calls register() explicitly and is not replayed by module exec.
    reload_module: str | None = None

    def __post_init__(self) -> None:
        for name, callback in (
            ("availability", self.availability),
            ("prepare_implementation", self.prepare_implementation),
            ("traits_factory", self.traits_factory),
        ):
            if callback is not None and not callable(callback):
                raise TypeError(f"Kernel {name} must be callable or None")
        object.__setattr__(
            self,
            "weight_preprocessor",
            _validate_weight_preprocessor(self.weight_preprocessor),
        )

    def supports_format_signature(
        self, format_signature: FormatSignature, *, ignore_layout: bool = False
    ) -> bool:
        return any(
            signature.roles == format_signature.roles
            and (ignore_layout or format_signature.layouts.issubset(signature.layouts))
            for signature in self.format_signatures
        )

    def format_signatures_for_storage_dtype(
        self,
        storage_dtype: torch.dtype,
        roles: str | Iterable[str],
    ) -> tuple[FormatSignature, ...]:
        """Return signatures whose selected role has storage_dtype.

        ``roles`` is explicit because the meaningful dtype role is an operator
        property, not a property of ``FormatSignature`` itself. Multiple roles
        are treated as alternatives, which is useful for operators whose dtype
        filter role depends on the concrete signature.
        """
        role_names = _normalize_roles(roles)
        return tuple(
            signature
            for signature in sorted(self.format_signatures, key=str)
            if any(
                signature.storage_dtype_for(role) == storage_dtype
                for role in role_names
            )
        )

    def format_signature_for_storage_dtype(
        self,
        storage_dtype: torch.dtype,
        roles: str | Iterable[str],
    ) -> FormatSignature | None:
        """Return the single matching signature, or raise if ambiguous."""
        matches = self.format_signatures_for_storage_dtype(storage_dtype, roles)
        if len(matches) > 1:
            role_list = ", ".join(_normalize_roles(roles)) or "none"
            raise ValueError(
                f"Kernel {self.name!r} has multiple format signatures for "
                f"storage dtype={storage_dtype} on role(s) {role_list}; "
                "use a full format signature"
            )
        return matches[0] if matches else None

    def storage_dtypes_for_role(
        self,
        roles: str | Iterable[str],
    ) -> frozenset[torch.dtype]:
        role_names = _normalize_roles(roles)
        return frozenset(
            dtype
            for dtype in (
                signature.storage_dtype_for(role)
                for signature in self.format_signatures
                for role in role_names
            )
            if dtype is not None
        )


@dataclass(frozen=True)
class RegistrySnapshot:
    """The registrations of a :class:`KernelRegistry` at one moment."""

    by_operator: dict[tuple[str, str], list[KernelSpec]]
    by_name: dict[str, KernelSpec]
    impls: dict[str, Callable | ImportRef[Callable]]
    resolved_impls: dict[str, Callable]
    deferred_profiles: dict[str, OpProfile | None] = field(default_factory=dict)


class KernelRegistry:
    """Central registry for all kernel implementations."""

    _instance: KernelRegistry | None = None

    def __init__(self) -> None:
        self._by_operator: dict[tuple[str, str], list[KernelSpec]] = defaultdict(list)
        self._by_name: dict[str, KernelSpec] = {}
        self._impls: dict[str, Callable | ImportRef[Callable]] = {}
        self._deferred_profiles: dict[str, OpProfile | None] = {}
        self._selection_cache: dict[tuple, SelectedKernel] = {}
        # Selections that found no kernel, keyed like the cache: the error message.
        self._missed_selections: dict[tuple, str] = {}
        self._resolved_impls: dict[str, Callable] = {}
        self._revision = 0
        self._resolution = Condition()
        self._resolving: dict[str, int] = {}
        self._waiting_for: dict[int, str] = {}
        self._resolved_specs: dict[str, tuple[KernelSpec, KernelSpec]] = {}
        self._import_records: ContextVar[
            tuple[list[tuple[KernelSpec, Callable]], ...]
        ] = ContextVar("kernel_import_records", default=())

    @classmethod
    def get(cls) -> KernelRegistry:
        """Get singleton registry instance."""
        if cls._instance is None:
            cls._instance = KernelRegistry()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Reset singleton (for testing)."""
        cls._instance = None

    # ---- Registration ----

    @contextmanager
    def record_imported_kernels(self) -> Iterator[list[tuple[KernelSpec, Callable]]]:
        """Record import-time declarations, including shadowed built-ins.

        Returns the declarations in order. A plugin loader can retain import side
        effects of dependencies when rolling back a failed entry point. Explicit
        registration calls after a module has loaded are not import side effects.
        Snapshot/restore remains responsible for restoring the registry state.
        """
        declarations: list[tuple[KernelSpec, Callable]] = []
        token = self._import_records.set((*self._import_records.get(), declarations))
        try:
            yield declarations
        finally:
            self._import_records.reset(token)

    def register(
        self,
        spec: KernelSpec,
        impl: Callable | ImportRef[Callable],
        *,
        profile: OpProfile | None = None,
    ) -> None:
        """Register a kernel and optionally profile a synchronous function."""
        deferred_profile: OpProfile | None = None
        if profile is not None:
            if _is_deferred_ref(impl):
                deferred_profile = profile
            else:
                from tokenspeed_kernel.op_profile import wrap_op_for_profiling

                impl = wrap_op_for_profiling(
                    impl,
                    spec=spec,
                    profile=profile,
                    use_builtin_contract=_is_builtin_registration(spec, impl),
                )
        if not spec.registration_module:
            # Direct registrations can also be made by a module body.
            if owner := _module_body_owner(sys._getframe(1)):
                spec = replace(spec, registration_module=owner, reload_module=owner)
        with self._resolution:
            if records := self._import_records.get():
                module = sys.modules.get(spec.registration_module)
                module_spec = vars(module).get("__spec__") if module else None
                # importlib marks modules while holding their import lock. This
                # distinguishes decorators run by import from later register().
                if getattr(module_spec, "_initializing", False):
                    for declarations in records:
                        declarations.append((spec, impl))
            previous = self._by_name.get(spec.name)
            if (
                previous is not None
                and spec.registration_module.startswith(f"{__package__}.")
                and not previous.registration_module.startswith(f"{__package__}.")
            ):
                # A built-in module may import after a plugin declared its override.
                # Loading the base implementation must not change that declaration.
                logger.debug(
                    f"Keeping kernel {spec.name!r} from {previous.registration_module}; "
                    f"ignoring built-in declaration from {spec.registration_module}"
                )
                return
            if spec.name in self._by_name:
                # Allow re-registration (plugin override)
                self._unregister(spec.name)

            self._by_name[spec.name] = spec
            self._impls[spec.name] = impl
            if deferred_profile is not None:
                self._deferred_profiles[spec.name] = deferred_profile
            self._revision += 1
            self._resolved_impls.pop(spec.name, None)
            self._resolved_specs.pop(spec.name, None)
            key = (spec.family, spec.mode)
            self._by_operator[key].append(spec)
            self._by_operator[key].sort(key=lambda s: s.priority, reverse=True)
            self._invalidate_cache(key)

    def snapshot(self) -> RegistrySnapshot:
        """Copy the registrations, so a failed module reload can put them back with :meth:`restore`."""
        with self._resolution:
            return RegistrySnapshot(
                by_operator={
                    key: list(specs) for key, specs in self._by_operator.items()
                },
                by_name=dict(self._by_name),
                impls=dict(self._impls),
                resolved_impls=dict(self._resolved_impls),
                deferred_profiles=dict(self._deferred_profiles),
            )

    def restore(self, snapshot: RegistrySnapshot) -> None:
        """Return to the registrations ``snapshot`` copied, dropping every cached selection."""
        with self._resolution:
            self._by_operator = defaultdict(
                list, {key: list(specs) for key, specs in snapshot.by_operator.items()}
            )
            self._by_name = dict(snapshot.by_name)
            self._impls = dict(snapshot.impls)
            self._resolved_impls = dict(snapshot.resolved_impls)
            self._deferred_profiles = dict(snapshot.deferred_profiles)
            self._revision += 1
            self._resolved_specs.clear()
            self._selection_cache.clear()
            self._missed_selections.clear()

    def replace_impls(self, replacements: Mapping[int, Callable]) -> None:
        """Swap each implementation whose ``id`` keys ``replacements`` for its value, dropping cached selections."""
        with self._resolution:
            for implementations in (self._impls, self._resolved_impls):
                for name, impl in implementations.items():
                    replacement = replacements.get(id(impl))
                    if replacement is not None:
                        implementations[name] = replacement
            self._revision += 1
            self._selection_cache.clear()
            self._missed_selections.clear()

    def unregister(self, name: str) -> None:
        """Remove the kernel registered as ``name``, if any, dropping its cached selections."""
        with self._resolution:
            self._unregister(name)

    def _unregister(self, name: str) -> None:
        if name not in self._by_name:
            return
        spec = self._by_name.pop(name)
        self._impls.pop(name, None)
        self._deferred_profiles.pop(name, None)
        self._resolved_impls.pop(name, None)
        self._revision += 1
        self._resolved_specs.pop(name, None)
        key = (spec.family, spec.mode)
        self._by_operator[key] = [s for s in self._by_operator[key] if s.name != name]
        self._invalidate_cache(key)

    # ---- Queries ----

    def get_by_name(self, name: str) -> KernelSpec | None:
        """Get a specific kernel spec by name."""
        return self._by_name.get(name)

    def resolve_spec(self, spec: KernelSpec) -> KernelSpec:
        """Resolve SDK-derived capability limits before candidate matching.

        The factory describes deployment constants, never request dimensions.
        Its result supplements the declaration without mutating its static traits.
        """
        if spec.traits_factory is None:
            return spec
        cached = self._resolved_specs.get(spec.name)
        if cached is not None and cached[0] is spec:
            return cached[1]
        traits = spec.traits_factory()
        if not isinstance(traits, dict) or any(
            not isinstance(name, str) or not isinstance(values, frozenset)
            for name, values in traits.items()
        ):
            raise TypeError(
                f"Kernel {spec.name!r} traits_factory must return named frozensets"
            )
        conflicts = spec.traits.keys() & traits.keys()
        if conflicts:
            raise ValueError(
                f"Kernel {spec.name!r} repeats declared traits: {sorted(conflicts)}"
            )
        resolved = replace(spec, traits={**spec.traits, **traits}, traits_factory=None)
        self._resolved_specs[spec.name] = (spec, resolved)
        return resolved

    def get_impl(self, name: str) -> Callable | None:
        """Resolve a selected implementation once, before constructing its plan."""
        return self._get_impl(name, revision=None)

    def _get_impl(self, name: str, *, revision: int | None) -> Callable | None:
        owner = get_ident()
        while True:
            with self._resolution:
                if revision is not None and revision != self._revision:
                    return None
                if name in self._resolved_impls:
                    return self._resolved_impls[name]
                impl = self._impls.get(name)
                if impl is None:
                    return None
                loading = self._resolving.get(name)
                if loading is not None:
                    visited = set()
                    while loading is not None and loading not in visited:
                        if loading == owner:
                            raise RuntimeError(
                                f"Circular kernel implementation resolution: {name}"
                            )
                        visited.add(loading)
                        dependency = self._waiting_for.get(loading)
                        loading = (
                            self._resolving.get(dependency)
                            if dependency is not None
                            else None
                        )
                    self._waiting_for[owner] = name
                    try:
                        self._resolution.wait()
                    finally:
                        self._waiting_for.pop(owner)
                    continue
                self._resolving[name] = owner
                spec = self._by_name[name]
            try:
                if spec.availability is not None and not spec.availability():
                    raise RuntimeError(
                        f"Kernel {name!r} is unavailable in this installation"
                    )
                if spec.prepare_implementation is not None:
                    spec.prepare_implementation()
                resolved = resolve_callable(impl)
                if _is_deferred_ref(impl):
                    resolved = _apply_profiling(
                        spec, resolved, self._deferred_profiles.get(name)
                    )
                with self._resolution:
                    if (
                        self._impls.get(name) is impl
                        and self._by_name.get(name) is spec
                    ):
                        return self._resolved_impls.setdefault(name, resolved)
            except Exception:
                with self._resolution:
                    if (
                        self._by_name.get(name) is spec
                        and self._impls.get(name) is impl
                    ):
                        raise
                # A failed constructor for a retired entry cannot reject its replacement.
            finally:
                with self._resolution:
                    self._resolving.pop(name)
                    self._resolution.notify_all()

    def bind_selection(
        self, choose: Callable[[], KernelSpec], *, cache_key: tuple | None
    ) -> tuple[KernelSpec, SelectedKernel]:
        """Rank and bind at one revision, optionally caching the selected callable.

        Provider imports and constructors can themselves publish registrations.
        Run them outside the lock and repeat admission if the registry changed.
        """
        from tokenspeed_kernel.selection import NoKernelFoundError, SelectedKernel

        while True:
            revision = self._revision
            try:
                spec = choose()
            except NoKernelFoundError as error:
                with self._resolution:
                    if revision != self._revision:
                        continue
                    if cache_key is not None:
                        self._missed_selections[cache_key] = str(error)
                raise
            impl = self._get_impl(spec.name, revision=revision)
            with self._resolution:
                if revision != self._revision:
                    continue
                assert impl is not None
                selected = SelectedKernel(spec.name, impl)
                if cache_key is not None:
                    self.cache_put(cache_key, selected)
                return spec, selected

    def get_for_operator(
        self,
        family: str,
        mode: str,
        *,
        features: frozenset[str] | None = None,
        platform: PlatformInfo | None = None,
        format_signature: FormatSignature | None = None,
        solution: str | None = None,
        ignore_layout: bool = False,
    ) -> list[KernelSpec]:
        """Get all kernels for an operator, optionally filtered."""
        specs = list(self._by_operator.get((family, mode), []))

        if features is not None:
            specs = [s for s in specs if features.issubset(s.features)]
        if platform:
            specs = [s for s in specs if s.capability.satisfied_by(platform)]
        if format_signature:
            specs = [
                s
                for s in specs
                if s.supports_format_signature(
                    format_signature, ignore_layout=ignore_layout
                )
            ]
        if solution:
            specs = [s for s in specs if s.solution == solution]

        return [
            self.resolve_spec(s)
            for s in specs
            if s.availability is None or s.availability()
        ]

    def list_operators(self) -> list[tuple[str, str]]:
        """List all registered (family, mode) pairs."""
        return list(self._by_operator.keys())

    def list_kernels(
        self,
        family: str | None = None,
        mode: str | None = None,
    ) -> list[KernelSpec]:
        """List registered kernel specs, optionally filtered."""
        if family and mode:
            return list(self._by_operator.get((family, mode), []))
        specs = list(self._by_name.values())
        if family:
            specs = [s for s in specs if s.family == family]
        if mode:
            specs = [s for s in specs if s.mode == mode]
        return specs

    def list_solutions(self, family: str, mode: str) -> list[str]:
        """List available solutions for an operator."""
        return list({s.solution for s in self._by_operator.get((family, mode), [])})

    # ---- Cache management ----

    def cache_get(self, key: tuple) -> SelectedKernel | None:
        """Look up a cached selection result."""
        return self._selection_cache.get(key)

    def cache_put(self, key: tuple, selected_kernel: SelectedKernel) -> None:
        """Store a selection result in the cache."""
        self._selection_cache[key] = selected_kernel

    def missed_selection(self, key: tuple) -> str | None:
        """Return the cached error message of a selection that found no kernel, or None.

        Args:
            key: The selection cache key ``select_kernel`` built for the query.
        """
        return self._missed_selections.get(key)

    def _invalidate_cache(self, key: tuple[str, str]) -> None:
        self._selection_cache = {
            k: v for k, v in self._selection_cache.items() if k[:2] != key
        }
        self._missed_selections = {
            k: v for k, v in self._missed_selections.items() if k[:2] != key
        }

    def clear_cache(self) -> None:
        with self._resolution:
            self._revision += 1
            self._selection_cache.clear()
            self._missed_selections.clear()


@dataclass(frozen=True)
class KernelMethod:
    """A preparation callback on the registry-owned implementation instance.

    Args:
        kernel_name: Entry that owns the stateful implementation.
        method: Preparation method to invoke on that same instance.
    """

    kernel_name: str
    method: str

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Call the named preparation method on the registered implementation.

        Args:
            *args: Positional arguments forwarded to the method.
            **kwargs: Keyword arguments forwarded to the method.

        Returns:
            The result of the preparation method.

        Raises:
            ValueError: No kernel is registered under `kernel_name`.
        """
        implementation = KernelRegistry.get().get_impl(self.kernel_name)
        if implementation is None:
            raise ValueError(f"Unknown kernel {self.kernel_name!r}")
        return getattr(implementation, self.method)(*args, **kwargs)


def _module_body_owner(frame: FrameType) -> str | None:
    """Find the module body that executes a declaration or a local registration helper."""
    namespace = frame.f_globals
    while frame is not None and frame.f_globals is namespace:
        if frame.f_code.co_name == "<module>":
            return namespace.get("__name__")
        frame = frame.f_back
    return None


def register_kernel(
    family: str,
    mode: str,
    *,
    name: str | None = None,
    features: set[str] | None = None,
    solution: str,
    capability: CapabilityRequirement | None = None,
    signatures: set[FormatSignature] | frozenset[FormatSignature],
    traits: dict[str, frozenset[Any]] | None = None,
    priority: Priority | int = Priority.PERFORMANT + 2,
    weight_preprocessor: Callable | tuple[tuple[str, ...], Callable] | None = None,
    availability: Callable[[], bool] | None = None,
    prepare_implementation: Callable[[], None] | None = None,
    traits_factory: Callable[[], dict[str, frozenset[Any]]] | None = None,
    profile: OpProfile | None = None,
) -> Callable:
    """Decorator to register a kernel function or stateful kernel class.

    ``name`` is the registry key that ``override=`` strings, ``describe_kernel``
    and profiler scopes show.

    ``priority`` accepts a :class:`Priority` band (recommended) or a raw ``int``
    in ``[0, 20)``. Within a band, add a small offset for relative preference,
    e.g. ``Priority.SPECIALIZED + 2``. See :class:`Priority` for the meaning of
    each band and how to choose between them.

    ``weight_preprocessor`` is a pair of source attribute names and a function
    accepting those tensors and returning the transformed tensors. Plain
    layer-mutating callbacks remain supported until their backends migrate.
    KernelMethod binds such preparation to the registry-owned implementation.

    ``availability`` probes optional-provider support after static filtering.
    ``traits_factory`` adds SDK-derived deployment limits before trait matching;
    it cannot replace declared traits or depend on request dimensions.
    ``prepare_implementation`` activates native bindings and validates the
    selected provider before its callable is materialized. ImportRef and
    FactoryRef declarations are resolved at that boundary and cached by entry.

    Returns:
        A decorator that records and returns the implementation or reference.

    ``profile`` opts synchronous functions into op/layer host metadata collection.
    Omission leaves the implementation unchanged; stateful classes are not yet supported.

    Example::

        from tokenspeed_kernel.signature import format_signatures

        @register_kernel(
            "attention", "decode",
            name="triton_attention_decode",
            features={"paged"},
            solution="triton",
            capability=CapabilityRequirement(
                min_arch_version=ArchVersion(10, 0),
                required_features=frozenset({"tensor_core:f8"}),
            ),
            signatures=format_signatures(
                ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16}
            ),
            # Narrowly gated on SM100 + tcgen05 → SPECIALIZED band.
            priority=Priority.SPECIALIZED + 1,
        )
        def triton_attention_decode(query, key_cache, value_cache, ...):
            ...
    """
    priority_int = _validate_priority(priority)
    normalized_weight_preprocessor = _validate_weight_preprocessor(weight_preprocessor)
    registration_module = sys._getframe(1).f_globals.get("__name__", "")

    def decorator(impl: Callable) -> Callable:
        kernel_name = name or f"{solution}_{family}_{mode}"

        spec = KernelSpec(
            name=kernel_name,
            family=family,
            mode=mode,
            solution=solution,
            features=frozenset(features or set()),
            format_signatures=frozenset(signatures),
            capability=capability or CapabilityRequirement(),
            traits=traits or {},
            priority=priority_int,
            weight_preprocessor=normalized_weight_preprocessor,
            availability=availability,
            prepare_implementation=prepare_implementation,
            registration_module=registration_module,
            reload_module=_module_body_owner(sys._getframe(1)),
            traits_factory=traits_factory,
        )

        if _is_deferred_ref(impl):
            KernelRegistry.get().register(spec, impl, profile=profile)
            return impl
        impl = _apply_profiling(spec, impl, profile)
        KernelRegistry.get().register(spec, impl)
        return impl

    return decorator


def describe_kernel(name: str) -> str:
    """Generate human-readable description of a kernel."""
    registry = KernelRegistry.get()
    spec = registry.get_by_name(name)
    if not spec:
        return f"Kernel '{name}' not found"

    band_str = priority_band_name(spec.priority)
    lines = [
        f"Kernel: {spec.name}",
        f"  Operator: {spec.family}.{spec.mode}",
        f"  Solution: {spec.solution}",
        f"  Priority: {spec.priority} ({band_str})",
        "  Format signatures: "
        + ("; ".join(str(p) for p in spec.format_signatures) or "none"),
        f"  Platform: {spec.capability}",
    ]
    if spec.weight_preprocessor is None:
        lines.append("  Weight preprocessor: none")
    else:
        fn = (
            spec.weight_preprocessor[1]
            if isinstance(spec.weight_preprocessor, tuple)
            else spec.weight_preprocessor
        )
        lines.append(f"  Weight preprocessor: {_callable_name(fn)}")
    return "\n".join(lines)


def load_builtin_kernels() -> None:
    if not KernelRegistry.get().list_kernels():
        # Registry was reset; clear cached ops modules so decorators re-run.
        for key in list(sys.modules.keys()):
            if key.startswith("tokenspeed_kernel.ops.") or (key + ".").startswith(
                "tokenspeed_kernel.numerics.torch."
            ):
                del sys.modules[key]
    # PyTorch references, the ground truth for numerics and benchmark checks.
    import tokenspeed_kernel.numerics.torch  # noqa: F401
    import tokenspeed_kernel.ops.attention  # noqa: F401
    import tokenspeed_kernel.ops.attention.dsa  # noqa: F401
    import tokenspeed_kernel.ops.attention.dsv41  # noqa: F401
    import tokenspeed_kernel.ops.attention.gdn  # noqa: F401
    import tokenspeed_kernel.ops.attention.kda  # noqa: F401
    import tokenspeed_kernel.ops.attention.kpool  # noqa: F401
    import tokenspeed_kernel.ops.attention.mamba2  # noqa: F401
    import tokenspeed_kernel.ops.attention.mha  # noqa: F401
    import tokenspeed_kernel.ops.attention.mla  # noqa: F401
    import tokenspeed_kernel.ops.attention.msa  # noqa: F401
    import tokenspeed_kernel.ops.attention.prologue  # noqa: F401
    import tokenspeed_kernel.ops.attention.qsa  # noqa: F401
    import tokenspeed_kernel.ops.attention.rmha  # noqa: F401
    import tokenspeed_kernel.ops.embedding  # noqa: F401
    import tokenspeed_kernel.ops.gemm  # noqa: F401
    import tokenspeed_kernel.ops.layernorm  # noqa: F401
    import tokenspeed_kernel.ops.moe  # noqa: F401
    import tokenspeed_kernel.ops.ple  # noqa: F401
    import tokenspeed_kernel.ops.quantization  # noqa: F401
    import tokenspeed_kernel.ops.residual  # noqa: F401
    import tokenspeed_kernel.ops.sampling  # noqa: F401
    import tokenspeed_kernel.ops.transform  # noqa: F401


def error_fn(*args, **kwargs):
    """A placeholder function when kernel is not properly imported or registered."""
    raise RuntimeError("Kernel implementation not found")


class ErrorClass:
    """A placeholder class when kernel implementation is not properly imported or registered."""

    def __init__(self, *args, **kwargs):
        raise RuntimeError("Kernel implementation not found")
