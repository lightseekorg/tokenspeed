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

"""Drafter registry: resolve a speculative algorithm to its drafter class.

The in-tree algorithms stay lazily imported (drafter modules pull in kernel
ops and model code, and this package init must stay importable from
lightweight contexts). Plugins extend the table through
:func:`register_drafter`: either a new algorithm name, or a draft-model-class
scoped entry that specializes an existing algorithm the way the in-tree
Inkling/DFlash2/DSpark cases do.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from types import ModuleType
from typing import TYPE_CHECKING

from tokenspeed_kernel.import_ref import ImportRef

if TYPE_CHECKING:
    import torch

    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.utils.server_args import ServerArgs

__all__ = [
    "get_drafter_impl",
    "needs_pd_draft_probs",
    "register_drafter",
    "registered_drafter_algorithms",
    "require_plugin_draft_checkpoint",
    "validate_drafter_algorithm",
]

#: Algorithms the in-tree resolution below serves.
_IN_TREE_ALGORITHMS = frozenset(
    {"EAGLE3", "EAGLE4", "MTP", "DFLASH", "DSPARK", "DFLY", "DUMMY"}
)


@dataclass
class _AlgorithmEntries:
    """Plugin entries for one algorithm: class-scoped first, then a default."""

    scoped: list[tuple[type | ImportRef[type], type | ImportRef[type]]] = field(
        default_factory=list
    )
    default: type | ImportRef[type] | None = None
    defaults_to_base_checkpoint: bool = False


_PLUGIN_DRAFTERS: dict[str, _AlgorithmEntries] = {}


def register_drafter(
    algorithm: str,
    drafter_cls: type | ImportRef[type],
    *,
    model_cls: type | ImportRef[type] | None = None,
    defaults_to_base_checkpoint: bool = False,
    override: bool = False,
) -> None:
    """Register a drafter class for a speculative algorithm.

    Args:
        algorithm: The ``--speculative-algorithm`` name. A new name adds an
            algorithm; an in-tree name may only be extended with a
            ``model_cls``-scoped entry (or replaced with ``override=True``).
        drafter_cls: The ``BaseDrafter`` subclass or its import reference.
        model_cls: When given, the entry applies only to draft models that
            are instances of this class. A reference names the defining module
            and qualified class name, or an already-loaded re-export. Scoped
            entries win over the algorithm default, most recently registered first.
        defaults_to_base_checkpoint: Whether this algorithm's draft weights
            live in the base checkpoint. Plugin launches explicitly select
            this with ``--draft-model-path-use-base``;
            one that omits every draft path is refused with that instruction
            (``require_plugin_draft_checkpoint``).
        override: Allow replacing an existing default entry (in-tree or
            plugin). Overrides are logged by the plugin loader.

    Raises:
        ValueError: A reference omits its class name, or an unscoped entry
            collides without ``override``.
    """
    if isinstance(model_cls, ImportRef) and model_cls.qualname is None:
        raise ValueError("A drafter model scope must name a class")
    existing = _PLUGIN_DRAFTERS.get(algorithm)
    if model_cls is None:
        taken = (existing is not None and existing.default is not None) or (
            algorithm in _IN_TREE_ALGORITHMS
        )
        if taken and not override:
            raise ValueError(
                f"drafter algorithm {algorithm!r} is already registered; pass "
                "override=True to replace it, or scope the entry with "
                "model_cls"
            )
    entries = _PLUGIN_DRAFTERS.get(algorithm)
    created = entries is None
    if entries is None:
        entries = _PLUGIN_DRAFTERS[algorithm] = _AlgorithmEntries()
    # Snapshot for the rollback: undoing must RESTORE what an override
    # replaced (an earlier plugin's default, the base-checkpoint flag), not
    # blank it — undos run in reverse registration order, so each one puts
    # back exactly the state it saw.
    prior_default = entries.default
    prior_defaults_to_base = entries.defaults_to_base_checkpoint
    if model_cls is not None:
        entries.scoped.insert(0, (model_cls, drafter_cls))
    else:
        entries.default = drafter_cls
    if defaults_to_base_checkpoint:
        entries.defaults_to_base_checkpoint = True

    def undo() -> None:
        if model_cls is not None:
            try:
                entries.scoped.remove((model_cls, drafter_cls))
            except ValueError:
                pass
        else:
            entries.default = prior_default
        entries.defaults_to_base_checkpoint = prior_defaults_to_base
        if created and entries.default is None and not entries.scoped:
            _PLUGIN_DRAFTERS.pop(algorithm, None)

    from tokenspeed.runtime.plugins import registry as plugin_registry

    plugin_registry.record_external(
        "drafter",
        (
            algorithm
            if model_cls is None
            else f"{algorithm}[{model_cls.qualname if isinstance(model_cls, ImportRef) else model_cls.__name__}]"
        ),
        undo,
    )


def registered_drafter_algorithms() -> frozenset[str]:
    """Every speculative algorithm name, in-tree and plugin-registered."""
    return _IN_TREE_ALGORITHMS | frozenset(_PLUGIN_DRAFTERS)


def validate_drafter_algorithm(name: str | None) -> None:
    """Reject an unknown ``--speculative-algorithm`` after plugin discovery.

    Args:
        name: The launch's algorithm name, or None when speculation is off.

    Raises:
        ValueError: The name matches no registered algorithm.
    """
    if name is None:
        return
    known = registered_drafter_algorithms()
    if name not in known:
        raise ValueError(
            f"unknown --speculative-algorithm {name!r}; available: {sorted(known)}"
        )


def require_plugin_draft_checkpoint(server_args: ServerArgs) -> None:
    """Refuse a plugin speculative launch that names no draft checkpoint.

    Server-args resolution defaults the draft path for the in-tree algorithms
    that read the base checkpoint. Plugin algorithms require an explicit draft
    path or ``--draft-model-path-use-base``. Without a path the launch would build
    no draft model and fail deep in the executor; say what to pass instead.

    Args:
        server_args: The launch's resolved server arguments.

    Raises:
        ValueError: A plugin algorithm launched without a draft checkpoint.
    """
    name = server_args.speculative_algorithm
    entries = _PLUGIN_DRAFTERS.get(name) if name is not None else None
    if entries is None or name in _IN_TREE_ALGORITHMS:
        return
    if server_args.speculative_draft_model_path is not None:
        return
    if entries.defaults_to_base_checkpoint:
        raise ValueError(
            f"--speculative-algorithm {name} reads its draft from the base "
            "checkpoint; pass --draft-model-path-use-base"
        )
    raise ValueError(
        f"--speculative-algorithm {name} needs a draft checkpoint: pass "
        "--speculative-draft-model-path or --draft-model-path-use-base"
    )


def _matches_model_scope(
    model: torch.nn.Module | None, scope: type | ImportRef[type]
) -> bool:
    if isinstance(scope, ImportRef):
        for base in type(model).__mro__:
            if (base.__module__, base.__qualname__) == (scope.module, scope.qualname):
                if scope.resolve() is not base:
                    raise ValueError(
                        f"Drafter scope {scope} resolves to a different class than the loaded model's base {base!r}"
                    )
                return True
        # A public re-export may already bind the model class. Inspect existing
        # namespaces without invoking a lazy module __getattr__ for other models.
        exported = sys.modules.get(scope.module)
        for name in scope.qualname.split("."):
            if not isinstance(exported, (ModuleType, type)):
                return False
            exported = vars(exported).get(name)
        return isinstance(exported, type) and isinstance(model, exported)
    return isinstance(model, scope)


def needs_pd_draft_probs(
    args: ServerArgs, drafter_impl: type[BaseDrafter] | None
) -> bool:
    """Resolve the PD contract for the loaded checkpoint on either role."""
    if args.speculative_algorithm == "DUMMY" and drafter_impl is None:
        drafter_impl = get_drafter_impl("DUMMY", None)
    if (
        args.disaggregation_mode not in ("prefill", "decode")
        or args.speculative_draft_tree
        or args.speculative_num_draft_tokens <= 1
        or drafter_impl is None
        or not drafter_impl.proposes_on_prefill
        or not drafter_impl.supports_speculative_sampling
        or (args.mapping.has_pp and not args.mapping.is_last_pp_rank)
    ):
        return False

    return True


def get_drafter_impl(
    spec_algo: str, model: torch.nn.Module | None
) -> type[BaseDrafter]:
    """Resolve the drafter class for ``spec_algo`` and a loaded draft model.

    Args:
        spec_algo: The speculative algorithm name from server args.
        model: The loaded draft model; None for model-free DUMMY drafting.

    Returns:
        The ``BaseDrafter`` subclass to instantiate (not an instance).
    """
    from tokenspeed.runtime.utils.env import global_server_args_dict

    if (
        global_server_args_dict.get("enable_dsv41_adaptive_dspark", False)
        or global_server_args_dict["enable_dp_local_cuda_graph"]
    ):
        from tokenspeed.runtime.models.deepseek_v41_dspark import (
            DeepseekV41ForCausalLMDSpark,
        )

        if spec_algo != "DSPARK" or not isinstance(model, DeepseekV41ForCausalLMDSpark):
            raise ValueError(
                "adaptive or local DP verification requires "
                "the native V4.1 DSpark model"
            )

    plugin = _PLUGIN_DRAFTERS.get(spec_algo)
    if plugin is not None:
        for model_cls, drafter_cls in plugin.scoped:
            if _matches_model_scope(model, model_cls):
                return (
                    drafter_cls.resolve()
                    if isinstance(drafter_cls, ImportRef)
                    else drafter_cls
                )
        if plugin.default is not None:
            return (
                plugin.default.resolve()
                if isinstance(plugin.default, ImportRef)
                else plugin.default
            )

    validate_drafter_algorithm(spec_algo)

    # Imports are local: drafter modules pull in kernel ops and model code,
    # and this package init must stay importable from lightweight contexts.
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.drafter.dfly import DFly
    from tokenspeed.runtime.execution.drafter.dspark import DSpark
    from tokenspeed.runtime.execution.drafter.dummy import DummyDrafter
    from tokenspeed.runtime.execution.drafter.eagle import Eagle
    from tokenspeed.runtime.execution.drafter.eagle_harness.drafter import Eagle4
    from tokenspeed.runtime.models.inkling_nextn import (
        InklingForConditionalGenerationNextN,
    )

    DRAFTER_MAPPING = {
        "EAGLE3": Eagle,
        "EAGLE4": Eagle4,
        "MTP": Eagle,
        "DFLASH": DFlash,
        "DSPARK": DSpark,
        "DFLY": DFly,
        "DUMMY": DummyDrafter,
    }

    if spec_algo == "DFLASH":
        from tokenspeed.runtime.execution.drafter.dflash2 import DFlash2
        from tokenspeed.runtime.execution.drafter.dflash2_domino import DFlash2Domino
        from tokenspeed.runtime.models.dflash2 import DFlash2DraftModel
        from tokenspeed.runtime.models.dflash2_domino import DFlash2DominoDraftModel

        if isinstance(model, DFlash2DominoDraftModel):
            return DFlash2Domino
        if isinstance(model, DFlash2DraftModel):
            return DFlash2

    # "MTP" covers two algorithms:
    # (1) Eagle-like MTP (e.g. DeepSeek) stays on Eagle in eagle.py;
    # (2) Vanilla MTP (e.g. Inkling) with multi-layer weights stays on Mtp in mtp.py.
    if spec_algo == "DSPARK":
        from tokenspeed.runtime.execution.drafter.inkling2 import Inkling2DSpark
        from tokenspeed.runtime.models.inkling2_mtp import (
            Inkling2ForConditionalGenerationMTP,
        )

        if isinstance(model, Inkling2ForConditionalGenerationMTP):
            return Inkling2DSpark

        from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (
            DeepseekV41DSpark,
        )
        from tokenspeed.runtime.models.deepseek_v41_dspark import (
            DeepseekV41ForCausalLMDSpark,
        )

        if isinstance(model, DeepseekV41ForCausalLMDSpark):
            return DeepseekV41DSpark
    if spec_algo == "MTP" and isinstance(model, InklingForConditionalGenerationNextN):
        from tokenspeed.runtime.execution.drafter.mtp import Mtp

        return Mtp
    return DRAFTER_MAPPING[spec_algo]
