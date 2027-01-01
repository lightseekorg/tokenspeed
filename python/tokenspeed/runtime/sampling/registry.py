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

from typing import TYPE_CHECKING

from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.platform import current_platform

DEFAULT_RANDOM_SEED = 48

if TYPE_CHECKING:
    from tokenspeed.runtime.configs.protocols import ConfigLike as PretrainedConfig
    from tokenspeed.runtime.sampling.backends.base import SamplingBackend
    from tokenspeed.runtime.utils.server_args import ServerArgs


DEFAULT_SAMPLING_BACKEND = "deepinfer"
_NVIDIA_ONLY_BACKENDS = frozenset({"flashinfer", "sonic"})
_BUILTIN_BACKEND_SPECS: dict[str, tuple[str, str]] = {
    "deepinfer": (
        "tokenspeed.runtime.sampling.backends.deepinfer",
        "DeepInferSamplingBackend",
    ),
    "flashinfer": (
        "tokenspeed.runtime.sampling.backends.flashinfer",
        "FlashInferSamplingBackend",
    ),
    "greedy": (
        "tokenspeed.runtime.sampling.backends.greedy",
        "GreedySamplingBackend",
    ),
    "sonic": (
        "tokenspeed.runtime.sampling.backends.sonic",
        "SonicSamplingBackend",
    ),
    "triton": (
        "tokenspeed.runtime.sampling.backends.triton",
        "TritonSamplingBackend",
    ),
}
BUILTIN_SAMPLING_BACKENDS = frozenset(_BUILTIN_BACKEND_SPECS)
_BACKEND_REGISTRY: dict[str, type[SamplingBackend] | ImportRef] = {
    name: ImportRef(*spec)
    for name, spec in _BUILTIN_BACKEND_SPECS.items()
    if name not in _NVIDIA_ONLY_BACKENDS or current_platform().is_nvidia
}


def resolve_sampling_backend_name(name: str | None) -> str:
    """Resolve an optional sampling backend name using the platform default."""
    if name is not None:
        return name
    platform = current_platform()
    if platform.is_nvidia:
        return "flashinfer"
    if platform.is_amd:
        return "greedy"
    return DEFAULT_SAMPLING_BACKEND


def sampling_backend_supports_dp_verify(name: str | None) -> bool:
    """Whether the resolved sampling backend supports Batch-DP verification.

    Resolves unmodified built-in backends without importing device modules,
    while checking ``_SUPPORTS_DP_VERIFY`` for plugin backends and overridden
    built-in names.
    """
    resolved_name = resolve_sampling_backend_name(name)
    entry = _BACKEND_REGISTRY.get(resolved_name)
    expected = _BUILTIN_BACKEND_SPECS.get(resolved_name)
    if expected is not None and (
        entry is None
        or (isinstance(entry, ImportRef) and (entry.module, entry.qualname) == expected)
        or (
            isinstance(entry, type)
            and (entry.__module__, entry.__qualname__) == expected
        )
    ):
        return resolved_name == "flashinfer"
    return bool(resolve_sampling_backend_class(resolved_name)._SUPPORTS_DP_VERIFY)


def validate_sampling_backend_name(name: str | None) -> None:
    """Reject unknown selections using declarations before ranks start."""
    choices = BUILTIN_SAMPLING_BACKENDS | _BACKEND_REGISTRY.keys()
    if name is not None and name not in choices:
        raise ValueError(
            f"Unknown sampling backend: {name!r}. Available: {sorted(choices)}"
        )


def register_backend(name: str, cls: type[SamplingBackend]) -> None:
    _BACKEND_REGISTRY[name] = cls


def get_sampling_backend_class(server_args: ServerArgs) -> type[SamplingBackend]:
    """Resolve the selected implementation and its admission capabilities."""
    return resolve_sampling_backend_class(server_args.sampling_backend)


def resolve_sampling_backend_class(name: str | None) -> type[SamplingBackend]:
    """Resolve a registered backend name, using the platform default for None."""
    name = resolve_sampling_backend_name(name)
    if name not in _BACKEND_REGISTRY:
        raise ValueError(
            f"Unknown sampling backend: {name!r}. Available: {list(_BACKEND_REGISTRY)}"
        )
    cls = _BACKEND_REGISTRY[name]
    if isinstance(cls, ImportRef):
        resolved = cls.resolve()
        if not isinstance(resolved, type):
            raise TypeError(
                f"Sampling backend {name!r} implementation {cls} is not a class"
            )
        _BACKEND_REGISTRY[name] = resolved
        return resolved
    return cls


def create_sampling_backend(
    server_args: ServerArgs,
    *,
    hf_config: PretrainedConfig,
    eos_token_ids: set[int] | None = None,
    max_bs: int,
    max_draft_tokens_per_req: int,
    device: str,
    random_seed: int = DEFAULT_RANDOM_SEED,
    max_req_pool_size: int = 0,
    vocab_size: int = 0,
    tp_group: tuple[int, ...] | None = None,
) -> SamplingBackend:
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig

    cls = get_sampling_backend_class(server_args)

    return cls(
        SamplingBackendConfig.from_server_args(
            server_args,
            hf_config=hf_config,
            eos_token_ids=eos_token_ids,
            max_bs=max_bs,
            max_draft_tokens_per_req=max_draft_tokens_per_req,
            device=device,
            random_seed=random_seed,
            max_req_pool_size=max_req_pool_size,
            vocab_size=vocab_size,
            tp_group=tp_group,
        )
    )
