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

"""Host-side bracket for live weight updates: the model update session.

An RL trainer replaces a serving model's parameters in place through many
partial ``load_weights`` calls -- one per NCCL broadcast on the distributed
path, whatever chunking the Model Updater SDK streams on the Mooncake path.
``weight_update_session`` opens ``begin_weight_update`` on every model that
implements the protocol (``BaseCausalLM``) before the first call and closes
``end_weight_update`` after the last, so each model derives its post-load
state exactly once over the whole update instead of once per chunk.

Complete updates require every model to provide its canonical checkpoint-name
contract. The session validates all models before deriving any post-load state.
A model outside ``BaseCausalLM`` takes no hooks itself: the session opens on
the causal LMs a multimodal wrapper holds, a speculative draft shell (which
holds none) takes none in partial mode, and both are rejected when
completeness is required.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager

import torch.distributed as dist
from torch import nn

from tokenspeed.runtime.layers.moe.peer_weights import (
    MoEPeerWeights,
    peer_weights_controller_for,
)
from tokenspeed.runtime.models.base.causal_lm import BaseCausalLM


def _agree_group_errors(
    cpu_group: dist.ProcessGroup | None,
    local_error: BaseException | None,
    phase: str,
) -> None:
    """Agree on local versus peer errors across ``cpu_group`` at ``phase``.

    Every rank joins ``dist.all_gather_object`` even when ``local_error`` is
    set so healthy peers do not hang in the collective. If ``local_error`` is
    set, it is re-raised after the gather; otherwise any peer failure raises a
    ``RuntimeError`` naming ``phase`` and the failing ranks so the caller can
    abort any opened weight-update sessions.
    """
    if cpu_group is not None:
        errors: list[str | None] = [None] * dist.get_world_size(cpu_group)
        dist.all_gather_object(
            errors,
            (
                None
                if local_error is None
                else f"{type(local_error).__name__}: {local_error}"
            ),
            group=cpu_group,
        )
        if local_error is None and any(error is not None for error in errors):
            failures = "; ".join(
                f"group rank {rank}: {error}"
                for rank, error in enumerate(errors)
                if error is not None
            )
            raise RuntimeError(f"Weight update aborted {phase}: {failures}")
    if local_error is not None:
        raise local_error


def _outermost_causal_lms(module: nn.Module) -> list[BaseCausalLM]:
    """The ``BaseCausalLM`` submodules of ``module`` not nested in another one."""
    found: list[BaseCausalLM] = []
    for child in module.children():
        if isinstance(child, BaseCausalLM):
            found.append(child)
        else:
            found.extend(_outermost_causal_lms(child))
    return found


def _open_session(model: BaseCausalLM, opened: list[BaseCausalLM]) -> None:
    """Begin ``model``'s weight-update session and record it in ``opened``."""
    if model._weight_update_active:
        raise RuntimeError(
            f"{type(model).__name__}: a weight-update session is already active"
        )
    try:
        model.begin_weight_update()
    except BaseException:
        # An override may open the base session before its own setup
        # fails. Do not leave that half-open session behind.
        model.abort_weight_update()
        raise
    opened.append(model)


def _require_owned_updates(model: nn.Module, controller: MoEPeerWeights) -> None:
    """Refuse a session whose model cannot write its owned peer shards."""
    if not controller.owned_updates_enabled:
        raise RuntimeError(
            f"{type(model).__name__}: peer expert weights are immutable; "
            "restart to change the checkpoint"
        )


def complete_weight_update_names(model: nn.Module) -> set[str]:
    """Return this model's canonical sources or refuse a complete load."""
    if not isinstance(model, BaseCausalLM):
        raise TypeError(
            f"{type(model).__name__} cannot validate a complete weight update"
        )
    names = model.required_weight_update_names()
    if not isinstance(names, set) or any(
        not isinstance(name, str) or not name for name in names
    ):
        raise TypeError(
            f"{type(model).__name__}: required checkpoint names must "
            "be a set of nonempty strings"
        )
    return names


@contextmanager
def weight_update_session(
    models: Sequence[nn.Module],
    *,
    require_complete: bool,
    cpu_group: dist.ProcessGroup | None,
    preflight: Callable[[], None] | None = None,
) -> Iterator[None]:
    """Bracket a live weight update of ``models``.

    ``end_weight_update`` runs only for the models whose session was opened,
    and only when the update body did not raise: a failed update leaves the
    model half-written, and deriving state from it would hide the failure
    behind a later, unrelated error. The session flag is still cleared on
    every opened model so the next update can start -- also when one model's
    ``end_weight_update`` raises, in which case the models after it are
    aborted rather than derived.

    Args:
        models: The modules the update streams into, target first.
        require_complete: Require every canonical checkpoint source exactly
            once before any model derives post-load state. Discarded weights
            need this contract; ordinary live updates may remain partial.
        cpu_group: Replica CPU group for agreement before peer quiesce and
            post-load hooks. None explicitly selects a local session without
            rank agreement.
        preflight: Optional local validation callback agreed across
            ``cpu_group`` before yielding or quiescing peer weight owners.
    """
    opened: list[BaseCausalLM] = []
    peer_controllers: list[MoEPeerWeights] = []
    setup_error: BaseException | None = None
    try:
        if require_complete and not models:
            raise ValueError("A complete weight update requires at least one model")
        for model in models:
            names = complete_weight_update_names(model) if require_complete else None
            if not isinstance(model, BaseCausalLM):
                controller = peer_weights_controller_for(model)
                if controller is not None:
                    _require_owned_updates(model, controller)
                    peer_controllers.append(controller)
                # A wrapper (a multimodal entry class) streams its text weights
                # into the causal LMs it holds; they derive once, at the end.
                for causal_lm in _outermost_causal_lms(model):
                    lm_controller = peer_weights_controller_for(causal_lm)
                    if lm_controller is not None and all(
                        lm_controller is not known for known in peer_controllers
                    ):
                        _require_owned_updates(causal_lm, lm_controller)
                        peer_controllers.append(lm_controller)
                    _open_session(causal_lm, opened)
                continue
            controller = peer_weights_controller_for(model)
            if controller is not None:
                _require_owned_updates(model, controller)
            _open_session(model, opened)
            if controller is not None:
                peer_controllers.append(controller)
            if names is not None:
                model._weight_update_required_names = set(names)
                model._weight_update_source_names = set()
                model.allow_redundant_checkpoint_names(
                    model.weight_discard_redundant_checkpoint_names()
                )
        if preflight is not None:
            preflight()
    except BaseException as exc:
        setup_error = exc
    try:
        _agree_group_errors(cpu_group, setup_error, "before loading")
    except BaseException:
        for model in opened:
            model.abort_weight_update()
        raise

    prepare_error: BaseException | None = None
    try:
        for controller in peer_controllers:
            controller.prepare_weight_update()
    except BaseException as exc:
        prepare_error = exc
    try:
        _agree_group_errors(cpu_group, prepare_error, "during peer preparation")
    except BaseException:
        for model in opened:
            model.abort_weight_update()
        raise

    local_error: BaseException | None = None
    try:
        yield
        # Target and draft can share storage. No model may derive from a
        # partially received version merely because it is first in this list.
        for model in opened:
            model._validate_weight_update_complete()
    except BaseException as exc:
        local_error = exc
    try:
        # Post-load hooks can use collectives. Every rank must finish
        # receiving and validating before any rank enters those hooks.
        _agree_group_errors(cpu_group, local_error, "before post-load")
    except BaseException:
        for model in opened:
            model.abort_weight_update()
        raise
    try:
        for controller in peer_controllers:
            controller.refresh_weights()
    except BaseException:
        for model in opened:
            model.abort_weight_update()
        raise
    for index, model in enumerate(opened):
        try:
            model.end_weight_update()
        except BaseException:
            # The raising override may not have reached the base cleanup.
            # Close it as well as the models not yet derived.
            for remaining in opened[index:]:
                remaining.abort_weight_update()
            raise
