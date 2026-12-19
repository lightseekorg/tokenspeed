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
    from transformers import PretrainedConfig

    from tokenspeed.runtime.sampling.backends.base import SamplingBackend
    from tokenspeed.runtime.utils.server_args import ServerArgs


BUILTIN_SAMPLING_BACKENDS = frozenset(
    {
        "greedy",
        "flashinfer",
        "flashinfer_full",
        "triton",
        "triton_full",
        "sonic",
        "ascend_full",
    }
)
_BACKEND_REGISTRY: dict[str, type[SamplingBackend] | ImportRef] = {
    name: ImportRef(f"tokenspeed.runtime.sampling.backends.{name}", cls)
    for name, cls in (
        ("greedy", "GreedySamplingBackend"),
        ("flashinfer", "FlashInferSamplingBackend"),
        ("flashinfer_full", "FlashInferFullSamplingBackend"),
        ("triton", "TritonSamplingBackend"),
        ("triton_full", "TritonFullSamplingBackend"),
    )
}
if current_platform().is_nvidia:
    _BACKEND_REGISTRY["sonic"] = ImportRef(
        "tokenspeed.runtime.sampling.backends.sonic", "SonicSamplingBackend"
    )
if current_platform().is_npu:
    _BACKEND_REGISTRY["ascend_full"] = ImportRef(
        "tokenspeed.runtime.sampling.backends.ascend_full", "AscendFullSamplingBackend"
    )


def _get_default_backend_name() -> str:
    if current_platform().is_nvidia:
        return "flashinfer"
    if current_platform().is_npu:
        return "ascend_full"
    return "greedy"


def _is_sampling_backend_available(backend_name: str) -> bool:
    """Check if a sampling backend is available."""
    platform = current_platform()

    if backend_name == "greedy":
        return True
    if backend_name == "flashinfer":
        if not platform.is_nvidia:
            return False
        try:
            from tokenspeed.runtime.sampling.backends import flashinfer  # noqa: F401

            return True
        except ImportError:
            return False
    if backend_name == "flashinfer_full":
        if not platform.is_nvidia:
            return False
        try:
            from tokenspeed.runtime.sampling.backends import (  # noqa: F401
                flashinfer_full,
            )

            return True
        except ImportError:
            return False
    if backend_name == "triton":
        return True
    if backend_name == "triton_full":
        return True
    if backend_name == "sonic":
        return platform.is_nvidia
    if backend_name == "ascend_full":
        if not platform.is_npu:
            return False
        try:
            from tokenspeed.runtime.sampling.backends import ascend_full  # noqa: F401

            return True
        except ImportError:
            return False
    return False


def _resolve_backend_name(server_args: ServerArgs) -> str:
    return server_args.sampling_backend or _get_default_backend_name()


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
    name = _resolve_backend_name(server_args)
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


def ascend_full_supports_dense_chain(server_args: ServerArgs) -> bool:
    """Resolve the registered Ascend implementation before admitting a chain."""
    from tokenspeed.runtime.plugins import ensure_loaded

    ensure_loaded()
    return (
        "ascend_full" in _BACKEND_REGISTRY
        and get_sampling_backend_class(server_args).supports_dense_chain_verify
    )


def create_sampling_backend(
    server_args: ServerArgs,
    *,
    hf_config: PretrainedConfig,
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
            max_bs=max_bs,
            max_draft_tokens_per_req=max_draft_tokens_per_req,
            device=device,
            random_seed=random_seed,
            max_req_pool_size=max_req_pool_size,
            vocab_size=vocab_size,
            tp_group=tp_group,
        )
    )
