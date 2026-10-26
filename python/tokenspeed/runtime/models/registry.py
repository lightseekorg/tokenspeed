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

"""Model registry helpers for resolving runtime model entry classes."""

from collections.abc import Set
from dataclasses import dataclass, field

import torch.nn as nn
from tokenspeed_kernel.import_ref import ImportRef

from tokenspeed.runtime.models.catalog import BUILTIN_MODELS
from tokenspeed.runtime.plugins.registry import (
    registered_architectures,
    registered_model,
)
from tokenspeed.runtime.utils import get_colorful_logger

logger = get_colorful_logger(__name__)


@dataclass
class _ModelRegistry:
    # Keyed by model_arch
    models: dict[str, type[nn.Module] | ImportRef[type[nn.Module]]] = field(
        default_factory=dict
    )

    def get_supported_archs(self) -> Set[str]:
        return self.models.keys() | registered_architectures()

    def _raise_for_unsupported(self, architectures: list[str]):
        all_supported_archs = self.get_supported_archs()

        raise ValueError(
            f"Model architectures {architectures} are not supported for now. "
            f"Supported architectures: {all_supported_archs}"
        )

    def _try_load_model_cls(self, model_arch: str) -> type[nn.Module] | None:
        registered = registered_model(model_arch)
        in_tree = self.models.get(model_arch)
        if registered is None:
            return in_tree.resolve() if isinstance(in_tree, ImportRef) else in_tree
        if in_tree is not None and not registered.override:
            raise ValueError(
                f"Plugin model {registered.implementation} registers architecture "
                f"{model_arch!r}, which the in-tree {in_tree} already "
                "serves; register it with override=True to replace it"
            )
        return registered.cls

    def _normalize_archs(
        self,
        architectures: str | list[str],
    ) -> list[str]:
        if isinstance(architectures, str):
            architectures = [architectures]
        if not architectures:
            logger.warning("No model architectures are specified")

        return architectures

    def resolve_model_cls(
        self,
        architectures: str | list[str],
    ) -> tuple[type[nn.Module], str]:
        architectures = self._normalize_archs(architectures)

        for arch in architectures:
            model_cls = self._try_load_model_cls(arch)
            if model_cls is not None:
                return (model_cls, arch)

        return self._raise_for_unsupported(architectures)


# Plugin architectures (in-tree and out-of-tree) register through
# ``tokenspeed.runtime.plugins.ensure_loaded`` (entry points in the
# ``tokenspeed.plugins`` group) and are resolved below via
# ``registered_architectures``/``registered_model``; BUILTIN_MODELS
# carries the in-tree model classes.
ModelRegistry = _ModelRegistry(dict(BUILTIN_MODELS))
