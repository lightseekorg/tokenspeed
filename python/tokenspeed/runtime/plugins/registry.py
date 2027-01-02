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

"""The registration surface of runtime plugins.

These functions are a plugin's whole import surface for registration. Each
writes one registry whose initial content is the in-tree table it replaced,
so in-tree and plugin entries resolve through the same lookup. A name that is
already registered raises unless the caller passes ``override=True``; an
override is logged, so replacing an in-tree entry is always a visible
decision in the plugin's source.

Registrations made while :func:`tokenspeed.runtime.plugins.ensure_loaded`
runs a plugin's ``register()`` are recorded under that plugin; if
``register()`` raises, they are undone so a failed plugin leaves no partial
state behind.
"""

from __future__ import annotations

import contextlib
import inspect
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from tokenspeed_kernel.import_ref import ImportRef

from tokenspeed.runtime.configs.model_profile import ModelProfile
from tokenspeed.runtime.configs.numerics import (
    register_model_rl_numerics,
    register_numerics_envelope,
)
from tokenspeed.runtime.plugins.server_args import (
    get_extra_server_args,
    register_extra_server_args,
)
from tokenspeed.runtime.utils import get_colorful_logger

if TYPE_CHECKING:
    from torch import device, nn
    from torch.distributed import ProcessGroup

    from tokenspeed.runtime.cache.host_storage import HostL2Allocator, SnapshotAllocator
    from tokenspeed.runtime.configs.model_config import AttentionArch, ModelConfig
    from tokenspeed.runtime.configs.protocols import ConfigLike as PretrainedConfig
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
    from tokenspeed.runtime.utils.server_args import ServerArgs

logger = get_colorful_logger(__name__)


def register_drafter(
    algorithm: str,
    drafter_cls: type | ImportRef[type],
    *,
    model_cls: type | ImportRef[type] | None = None,
    defaults_to_base_checkpoint: bool = False,
    override: bool = False,
) -> None:
    """Register a speculative-decoding drafter; see the drafter registry.

    Thin re-export of
    :func:`tokenspeed.runtime.execution.drafter.register_drafter`, imported
    lazily so registration stays cheap in lightweight contexts.
    """
    from tokenspeed.runtime.execution.drafter import (
        register_drafter as _register_drafter,
    )

    _register_drafter(
        algorithm,
        drafter_cls,
        model_cls=model_cls,
        defaults_to_base_checkpoint=defaults_to_base_checkpoint,
        override=override,
    )


__all__ = [
    "PostModelInitContext",
    "PostModelInitHook",
    "register_post_model_init_hook",
    "get_post_model_init_hooks",
    "register_host_l2_allocator",
    "create_host_l2_allocator",
    "register_snapshot_allocator",
    "create_snapshot_allocator",
    "PostProfileReserveHook",
    "register_post_profile_reserve_hook",
    "get_post_profile_reserve_hooks",
    "PeerHostRegionPlanner",
    "register_peer_host_region_planner",
    "get_peer_host_region_planner",
    "register_trace_provider",
    "get_trace_provider",
    "TraceProvider",
    "register_drafter",
    "ModelProfile",
    "RegisteredModel",
    "register_attention_backend",
    "register_cache_pool",
    "register_cache_recipe",
    "register_config",
    "register_linear_attention_backend",
    "register_model",
    "register_numerics_envelope",
    "register_model_rl_numerics",
    "register_sampling_backend",
    "register_extra_server_args",
    "get_extra_server_args",
    "registered_architectures",
    "registered_model",
    "resolve_model_profile",
]


@dataclass(frozen=True)
class RegisteredModel:
    """Model facts and an independently resolvable execution class.

    Attributes:
        implementation: The model entry class or its import reference.
        profile_factory: Lightweight model facts, callable before model loading.
        override: Whether the registration may replace an in-tree class of
            the same architecture name.
    """

    implementation: type[nn.Module] | ImportRef[type[nn.Module]]
    profile_factory: Callable[[PretrainedConfig], ModelProfile]
    override: bool

    @property
    def cls(self) -> type[nn.Module]:
        """Resolve the execution class when a model loader needs it."""
        implementation = self.implementation
        if isinstance(implementation, ImportRef):
            implementation = implementation.resolve()
        if not isinstance(implementation, type):
            raise TypeError(
                f"Model implementation {self.implementation} is not a class"
            )
        return implementation

    def model_profile(self, hf_config: PretrainedConfig) -> ModelProfile:
        """Read model facts without resolving the execution implementation."""
        profile = self.profile_factory(hf_config)
        if not isinstance(profile, ModelProfile):
            raise TypeError(
                f"Model profile factory returned {type(profile).__name__}, not ModelProfile"
            )
        return profile


@dataclass
class _Recording:
    """Registrations made by one plugin's ``register()``."""

    names: dict[str, list[str]] = field(default_factory=dict)
    undo: list[Callable[[], None]] = field(default_factory=list)


# Plugin model classes, keyed by architecture name. In-tree classes stay in
# ``tokenspeed.runtime.models.registry``, which consults this table first;
# keeping it separate lets every process resolve a profile without importing
# every in-tree model module.
_MODELS: dict[str, RegisteredModel] = {}
_MISSING = object()
_active: _Recording | None = None


@contextlib.contextmanager
def recording() -> Iterator[_Recording]:
    """Collect the registrations of one plugin ``register()`` call.

    Used by the plugin loader only. On an exception inside the block, every
    registration made in it is undone before the exception propagates.
    """
    global _active
    if _active is not None:
        raise RuntimeError("plugin registrations cannot be recorded re-entrantly")
    _active = _Recording()
    record = _active
    try:
        yield record
    except BaseException:
        for undo in reversed(record.undo):
            undo()
        raise
    finally:
        _active = None


def _put(table: dict, key: Any, value: Any, *, kind: str, override: bool) -> None:
    previous = table.get(key, _MISSING)
    if previous is not _MISSING:
        if not override:
            raise ValueError(
                f"{kind} {key!r} is already registered; pass override=True to "
                "replace it"
            )
        logger.warning(f"Plugin registration overrides {kind} {key!r}")
    table[key] = value

    def undo() -> None:
        if previous is _MISSING:
            del table[key]
        else:
            table[key] = previous

    if _active is not None:
        _active.names.setdefault(kind, []).append(str(key))
        _active.undo.append(undo)


def record_external(kind: str, name: str, undo) -> None:
    """Let a registry outside this module join a plugin recording.

    Args:
        kind: Registration kind for the loader's per-plugin summary line.
        name: The registered name, for the same summary.
        undo: Zero-argument callable reverting the registration; run (in
            reverse order) when the plugin's ``register()`` raises.
    """
    if _active is not None:
        _active.names.setdefault(kind, []).append(str(name))
        _active.undo.append(undo)


@dataclass(frozen=True, kw_only=True)
class PostModelInitContext:
    """Startup inputs available after local language-model initialization.

    Encode-only engines do not invoke these hooks.

    Target and local draft weights, multimodal runtimes and communication
    buffers are ready. The host has read its tokenizer and captured available
    checkpoint metadata.
    Cache profiling and allocation have not started. No device model escapes
    through this context; hooks must not retain it beyond startup.

    ``world_cpu_group`` includes every language-model engine rank, including pipeline stages
    without a local draft. It is None for a single-rank engine. Hooks own any
    synchronization they require and must use the same order on every rank.
    This group does not coordinate other engines sharing a checkpoint source.
    Hooks must not retain GPU allocations after startup, except in the memory
    saver's CPU-backed named regions that participate in weights release/resume.
    """

    server_args: ServerArgs
    model_config: ModelConfig
    draft_model_config: ModelConfig | None
    mapping: Mapping
    device: device
    world_cpu_group: ProcessGroup | None


PostModelInitHook = Callable[[PostModelInitContext], None]
_POST_MODEL_INIT_HOOKS: dict[str, PostModelInitHook] = {}


def register_post_model_init_hook(name: str, hook: PostModelInitHook) -> None:
    """Register a synchronous callback before the first cache build.

    Names are unique. Callbacks run once per language-model engine rank, in name order, after
    both target and local draft initialization. Exceptions fail startup.
    """
    if not name or name != name.strip():
        raise ValueError(
            "Post-model-init hook name must be nonempty without surrounding whitespace"
        )
    if not callable(hook):
        raise TypeError("Post-model-init hook must be callable")
    for target in (hook, hook.__call__):
        if (
            inspect.iscoroutinefunction(target)
            or inspect.isasyncgenfunction(target)
            or inspect.isgeneratorfunction(target)
        ):
            raise TypeError("Post-model-init hook must be synchronous")
    _put(_POST_MODEL_INIT_HOOKS, name, hook, kind="post_model_init", override=False)


def get_post_model_init_hooks() -> tuple[PostModelInitHook, ...]:
    """Return an immutable snapshot of the hooks in deterministic name order."""
    return tuple(
        _POST_MODEL_INIT_HOOKS[name] for name in sorted(_POST_MODEL_INIT_HOOKS)
    )


HostL2AllocatorFactory = Callable[["ServerArgs"], "HostL2Allocator | None"]
_HOST_L2_ALLOCATORS: dict[str, HostL2AllocatorFactory] = {}


def register_host_l2_allocator(
    device: str, factory: HostL2AllocatorFactory, *, override: bool = False
) -> None:
    """Register a local Host L2 factory that runs before device initialization.

    Select the same allocator type or None on every rank from launch arguments
    alone. Report a missing local pool from available_bytes via OSError.
    """
    _put(
        _HOST_L2_ALLOCATORS,
        device,
        factory,
        kind="Host L2 allocator",
        override=override,
    )


def create_host_l2_allocator(server_args: ServerArgs) -> HostL2Allocator | None:
    """A missing factory or a factory returning None selects the built-in allocator."""
    factory = _HOST_L2_ALLOCATORS.get(server_args.device)
    return factory(server_args) if factory is not None else None


SnapshotAllocatorFactory = Callable[["ServerArgs"], "SnapshotAllocator | None"]
_SNAPSHOT_ALLOCATORS: dict[str, SnapshotAllocatorFactory] = {}


def register_snapshot_allocator(
    device: str, factory: SnapshotAllocatorFactory, *, override: bool = False
) -> None:
    """Select local snapshot storage independently of the L2 prefix tier."""
    _put(
        _SNAPSHOT_ALLOCATORS,
        device,
        factory,
        kind="snapshot allocator",
        override=override,
    )


def create_snapshot_allocator(server_args: ServerArgs) -> SnapshotAllocator | None:
    factory = _SNAPSHOT_ALLOCATORS.get(server_args.device)
    return factory(server_args) if factory is not None else None


PostProfileReserveHook = Callable[["ServerArgs", int], int]
_POST_PROFILE_RESERVE_HOOKS: dict[str, PostProfileReserveHook] = {}


def register_post_profile_reserve_hook(name: str, hook: PostProfileReserveHook) -> None:
    """Register a synchronous callback returning extra post-profile bytes to reserve."""
    if not name or name != name.strip():
        raise ValueError(
            "Post-profile reserve hook name must be nonempty without surrounding whitespace"
        )
    if not callable(hook):
        raise TypeError("Post-profile reserve hook must be callable")
    for target in (hook, hook.__call__):
        if (
            inspect.iscoroutinefunction(target)
            or inspect.isasyncgenfunction(target)
            or inspect.isgeneratorfunction(target)
        ):
            raise TypeError("Post-profile reserve hook must be synchronous")
    _put(
        _POST_PROFILE_RESERVE_HOOKS,
        name,
        hook,
        kind="post_profile_reserve",
        override=False,
    )


def get_post_profile_reserve_hooks() -> tuple[tuple[str, PostProfileReserveHook], ...]:
    """Return an immutable snapshot of (name, hook) pairs in deterministic name order."""
    return tuple(
        (name, _POST_PROFILE_RESERVE_HOOKS[name])
        for name in sorted(_POST_PROFILE_RESERVE_HOOKS)
    )


# A planner maps the pool length and compact parent stride to consecutive region
# lengths. All sizes are in bytes.
PeerHostRegionPlanner = Callable[[int, int], tuple[int, ...]]
_PEER_HOST_REGION_PLANNERS: dict[str, PeerHostRegionPlanner] = {}


def register_peer_host_region_planner(
    device: str, planner: PeerHostRegionPlanner, *, override: bool = False
) -> None:
    """Register a peer Host memory region planner for a device type."""
    _put(
        _PEER_HOST_REGION_PLANNERS,
        device,
        planner,
        kind="peer_host_regions",
        override=override,
    )


def get_peer_host_region_planner(device: str) -> PeerHostRegionPlanner | None:
    """Return the device plugin's planner, or None for one contiguous region."""
    return _PEER_HOST_REGION_PLANNERS.get(device)


# The request ID is an input to the provider, not a prescribed encoding.
TraceProvider = Callable[[str], tuple[str, str | None] | None]
_TRACE_PROVIDERS: dict[str, TraceProvider] = {}


def register_trace_provider(name: str, provider: TraceProvider) -> None:
    """Register a named provider of custom context for native request spans.

    The provider receives the request ID and returns (trace_id, optional
    parent_span_id), or None to retain native generation. It may compute IDs,
    recover propagated context, or use another application-specific policy.
    It runs on the export thread and must be short, nonblocking and GPU-free.
    Registration alone does not activate it; select its name with
    --trace-provider. Duplicate names are rejected.
    """
    if not name or name != name.strip():
        raise ValueError(
            "Trace provider name must be nonempty without surrounding whitespace"
        )
    if not callable(provider):
        raise TypeError("Trace provider must be callable")
    for target in (provider, provider.__call__):
        if (
            inspect.iscoroutinefunction(target)
            or inspect.isasyncgenfunction(target)
            or inspect.isgeneratorfunction(target)
        ):
            raise TypeError(
                "Trace provider must be synchronous and return context directly"
            )
    _put(
        _TRACE_PROVIDERS,
        name,
        provider,
        kind="trace provider",
        override=False,
    )


def get_trace_provider(name: str) -> TraceProvider:
    """Return a registered provider; an unknown selection fails startup."""
    try:
        return _TRACE_PROVIDERS[name]
    except KeyError:
        raise ValueError(
            f"Unknown trace provider {name!r}; registered: {sorted(_TRACE_PROVIDERS)}"
        ) from None


def register_model(
    cls: type[nn.Module] | ImportRef[type[nn.Module]],
    *,
    architectures: tuple[str, ...] = (),
    profile_factory: Callable[[PretrainedConfig], ModelProfile] | None = None,
    override: bool = False,
) -> None:
    """Register a model entry class.

    Args:
        cls: The entry class or an import reference to it.
        architectures: HF ``architectures`` names the class serves; empty
            means the concrete class name. Import references require explicit names.
        profile_factory: Model facts independent of execution imports. Required
            for an import reference; a concrete class may supply model_profile.
        override: Allow replacing a class already registered, in tree or by
            another plugin, under one of these names. A collision with an
            in-tree class is detected when the model loader first resolves
            the architecture.

    Raises:
        TypeError: The registration has no callable profile factory, or a
            reference omits its architecture names.
        ValueError: A name is already registered and ``override`` is False.
    """
    if isinstance(cls, ImportRef):
        if not architectures or profile_factory is None:
            raise TypeError(
                "A model import reference requires architectures and profile_factory"
            )
    elif profile_factory is None:
        profile_factory = getattr(cls, "model_profile", None)
    if not callable(profile_factory):
        raise TypeError(
            "A model registration requires a callable model_profile factory"
        )
    names = architectures or (cls.__name__,)
    for name in names:
        _put(
            _MODELS,
            name,
            RegisteredModel(cls, profile_factory, override),
            kind="model",
            override=override,
        )


def registered_model(architecture: str) -> RegisteredModel | None:
    """Return the plugin registration for ``architecture``, if any."""
    return _MODELS.get(architecture)


def register_sampling_backend(
    name: str, cls: type | ImportRef[type], *, override: bool = False
) -> None:
    """Register a plugin sampling backend with transactional activation.

    Unlike in-tree backend imports, this explicit registration is reverted if
    the plugin fails to activate. The selected name is accepted by the CLI and
    resolved through the ordinary sampling registry at execution startup.
    """
    from tokenspeed.runtime.sampling.registry import (
        _BACKEND_REGISTRY,
        BUILTIN_SAMPLING_BACKENDS,
    )

    if (
        name in BUILTIN_SAMPLING_BACKENDS
        and name not in _BACKEND_REGISTRY
        and not override
    ):
        raise ValueError(
            f"sampling backend {name!r} is already registered; pass override=True to replace it"
        )
    _put(_BACKEND_REGISTRY, name, cls, kind="sampling backend", override=override)


def registered_architectures() -> frozenset[str]:
    """Return every architecture name registered by plugins."""
    return frozenset(_MODELS)


def resolve_model_profile(
    architectures: Iterable[str], hf_config: PretrainedConfig
) -> tuple[str, ModelProfile] | None:
    """Return the first registered architecture and its profile, if any.

    Args:
        architectures: Candidate architecture names in the order the model
            loader walks them, so the profile and the loaded class come from
            the same list.
        hf_config: The checkpoint config handed to ``model_profile``.

    Returns:
        ``(architecture, profile)``, or None when no candidate is registered
        by a plugin (in-tree models still resolve through the architecture
        tables). The loader checks that it builds the class of exactly this
        architecture.
    """
    for architecture in architectures:
        registered = _MODELS.get(architecture)
        if registered is None:
            continue
        return architecture, registered.model_profile(hf_config)
    return None


def _mirror_autoconfig(model_type: str, cls: type[PretrainedConfig], *, override: bool):
    """Register ``model_type`` with Transformers' AutoConfig, reversibly.

    Mirrors the in-tree table so Transformers' own lookups (e.g. from
    AutoTokenizer) resolve the type too. Best effort, as in tree: a type
    Transformers already ships keeps serving its lookups unless the plugin
    overrides it. A failed plugin must not stay resolvable through AutoConfig,
    so the mutation joins the recording's rollback — which needs the mapping's
    private extra-content table. If a Transformers release moves it, the
    mirror is skipped rather than made load-blocking or irreversible.
    """
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    extra = vars(CONFIG_MAPPING).get("_extra_content")
    if not isinstance(extra, dict):
        logger.warning(
            f"Transformers' AutoConfig mapping has no extra-content table; "
            f"not mirroring config model_type {model_type!r} into AutoConfig"
        )
        return
    prior = extra.get(model_type, _MISSING)
    try:
        AutoConfig.register(model_type, cls, exist_ok=override)
    except ValueError:
        # Transformers ships this type and the plugin did not override it.
        return

    def undo() -> None:
        if prior is _MISSING:
            extra.pop(model_type, None)
        else:
            extra[model_type] = prior

    record_external("AutoConfig model_type", model_type, undo)


def register_config(
    cls: type[PretrainedConfig],
    *,
    model_type: str | None,
    architectures: tuple[str, ...] = (),
    override: bool = False,
) -> None:
    """Register an HF config class for checkpoints of a plugin model.

    ``get_config`` resolves a checkpoint's ``model_type`` first and then its
    first ``architectures`` entry, so a checkpoint whose ``config.json``
    carries no ``model_type`` is still parsed by its own class.

    Args:
        cls: The ``PretrainedConfig`` subclass.
        model_type: ``config.json`` ``model_type`` the class parses, or None
            when checkpoints are identified by architecture only.
        architectures: Architecture names the class parses.
        override: Allow replacing an existing registration.

    Raises:
        ValueError: Nothing to key the class by, or a key is already
            registered and ``override`` is False.
    """
    from tokenspeed.runtime.utils import hf_transformers_utils

    if model_type is None and not architectures:
        raise ValueError("register_config needs a model_type or architectures")
    if model_type is not None:
        _put(
            hf_transformers_utils._CONFIG_REGISTRY,
            model_type,
            cls,
            kind="config model_type",
            override=override,
        )
        _mirror_autoconfig(model_type, cls, override=override)
    for architecture in architectures:
        _put(
            hf_transformers_utils._ARCHITECTURE_CONFIG_REGISTRY,
            architecture,
            cls,
            kind="config architecture",
            override=override,
        )


def register_attention_backend(
    name: str,
    archs: set[AttentionArch],
    cls: type[AttentionBackend] | ImportRef[type[AttentionBackend]],
    *,
    override: bool = False,
) -> None:
    """Register a full-attention backend selectable by ``--attention-backend``.

    Args:
        name: Backend name.
        archs: Attention architectures the backend serves.
        cls: The backend class.
        override: Allow replacing an existing backend of this name.
    """
    from tokenspeed.runtime.layers.attention.registration import _BACKEND_REGISTRY

    _put(
        _BACKEND_REGISTRY,
        name,
        (set(archs), cls),
        kind="attention backend",
        override=override,
    )


def register_linear_attention_backend(
    name: str,
    factory: Callable[..., AttentionBackend],
    *,
    override: bool = False,
) -> None:
    """Register the backend for a model's linear-attention layers.

    A profile's ``linear_attention`` names one of these. The hybrid wrapper
    routes the model's linear layers to the backend the factory builds.

    Args:
        name: Linear-attention backend name.
        factory: ``factory(server_args, config) -> AttentionBackend``, where
            ``config`` is the model's ``AttnConfig``.
        override: Allow replacing an existing backend of this name.
    """
    from tokenspeed.runtime.layers.attention.registration import _LINEAR_ATTN_BACKENDS

    _put(
        _LINEAR_ATTN_BACKENDS,
        name,
        factory,
        kind="linear attention backend",
        override=override,
    )


def register_cache_recipe(
    family: str,
    recipe: Callable[..., Any],
    *,
    override: bool = False,
) -> None:
    """Register the cache recipe of a cache family.

    Args:
        family: Cache family name a profile's ``cache_family`` refers to.
        recipe: A ``CacheRecipe`` subclass (or factory) accepting the recipe
            keyword arguments; a subclass must declare ``family == family``.
        override: Allow replacing an existing recipe of this family.
    """
    from tokenspeed.runtime.layers.attention.kv_cache.registration import _RECIPES

    if isinstance(recipe, type):
        try:
            declared = recipe.family
        except AttributeError:
            raise ValueError(
                f"recipe {recipe.__name__} must declare family = {family!r}"
            ) from None
    else:
        declared = family
    if declared != family:
        raise ValueError(
            f"recipe {recipe.__name__} declares family {declared!r}, "
            f"registered as {family!r}"
        )
    _put(_RECIPES, family, recipe, kind="cache recipe", override=override)


def register_cache_pool(
    family: str,
    factory: Callable[..., Any],
    *,
    override: bool = False,
) -> None:
    """Register the cache pool factory of a cache family.

    Args:
        family: Cache family name.
        factory: ``factory(spec, config, arena, *, num_layers, rank,
            field_layer_offset) -> CachePool``.
        override: Allow replacing an existing factory of this family.
    """
    from tokenspeed.runtime.layers.attention.kv_cache.registration import (
        _POOL_FACTORIES,
    )

    _put(
        _POOL_FACTORIES,
        family,
        factory,
        kind="cache pool",
        override=override,
    )
