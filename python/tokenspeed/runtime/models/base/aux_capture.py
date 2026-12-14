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

"""Aux hidden-state capture (EAGLE3/DFLASH taps) shared by target models.

EAGLE3 and DFLASH drafts read *taps*: hidden states of chosen target layers,
collected during the target's forward. A checkpoint names target layer ``i``
(a layer *output*). Layer ``i``'s output is the residual stream entering layer
``i + 1``, so the target taps the input of layer ``i + 1``; the backbone's
``layers_to_capture`` holds these shifted *capture indices*.

Two mixins split the work between the two objects a model is made of:

* :class:`AuxCaptureModelMixin` goes on the backbone (the ``nn.Module`` with
  the layer loop). It owns the per-forward tap list, the per-layer hand-off
  (which layers get the list, and passing each new tap to the drafter's
  ``ctx.target_capture_sink``) and the forward's return value.
* :class:`AuxCaptureCausalLMMixin` goes on the entry class (the
  ``BaseCausalLM`` the registry builds). It opts the model in to EAGLE3/DFLASH
  attach, validates the checkpoint's layer ids against the taps the backbone
  can produce, installs ``layers_to_capture``, and refuses
  ``--decode-monokernel``.

How to add capture to a new model
---------------------------------

1. Backbone: inherit :class:`AuxCaptureModelMixin` (``BaseTransformerModel``
   already does), call ``self.init_aux_capture()`` in ``__init__``, and write
   the layer loop as::

       aux_hidden_states: list[torch.Tensor] = []
       for layer_idx, layer in enumerate(self.layers):
           taps = self.layer_taps(layer_idx, aux_hidden_states)
           hidden_states, residual = layer(..., aux_hidden_states=taps)
           self.hand_over_tap(layer_idx, taps, ctx)
       ...
       return hidden_states, self.aux_capture_output(aux_hidden_states)

2. Layer: when it gets a list, append its tap (for example with
   ``capture_layer_input``) before anything overwrites that state. Append on
   an idle forward too (a zero-row tap), so that every rank and every forward
   hands over the same taps.
3. Entry class: inherit :class:`AuxCaptureCausalLMMixin` before
   ``BaseCausalLM`` instead of setting ``supports_aux_capture = True``.
4. If the backbone has decode monokernel layers that run a whole layer in one
   launch (and so expose no tap), override ``_decode_monokernel``.
5. Tests: one forward with taps (each tap equals its layer's input), one
   without (the no-tap return value), and the id refusals.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import torch

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.context import (
        ForwardContext,
        TargetCaptureSink,
    )


def notify_target_capture(
    sink: TargetCaptureSink,
    capture_idx_map: dict[int, int],
    layer_idx: int,
    aux_hidden_states: list[torch.Tensor],
) -> None:
    """Hand the tap capture layer ``layer_idx`` just appended to the
    forward's sink.

    Skipped when the capture layer appended no tap: an idle forward skips
    BaseDecoderLayer's attention block, so nothing was appended. Layers that
    append an empty tap on an idle forward still hand over the zero-row tensor.

    Args:
        sink: The forward's ``ctx.target_capture_sink``.
        capture_idx_map: Capture layer index to the draft's positional tap
            index; layers absent from it are not handed over.
        layer_idx: The capture layer that just ran.
        aux_hidden_states: The taps collected so far in this forward.
    """
    capture_idx = capture_idx_map.get(layer_idx)
    if capture_idx is None or len(aux_hidden_states) != capture_idx + 1:
        return
    sink.on_target_capture(capture_idx, aux_hidden_states[capture_idx])


class AuxCaptureModelMixin:
    """Backbone half of aux capture: collect the taps during the forward.

    State (installed by :class:`AuxCaptureCausalLMMixin`):

    * ``layers_to_capture``: the capture indices. Index ``j < num_layers``
      taps the input of layer ``j``; index ``num_layers + 1`` taps the final
      norm's residual (only where ``taps_final_norm_residual``). Empty means
      no draft reads taps.
    * ``_dflash_capture_idx_map``: capture index to the draft's positional tap
      index, for the sink hand-off. Empty for EAGLE3, which reads the
      returned taps instead.
    """

    #: Whether the forward also taps the final norm's residual (the last
    #: layer's output) as capture index ``num_layers + 1``. Without it, a
    #: checkpoint cannot name the last layer.
    taps_final_norm_residual: ClassVar[bool] = False

    layers_to_capture: list[int] | set[int]
    _dflash_capture_idx_map: dict[int, int]

    def init_aux_capture(self) -> None:
        """Start with no taps; call from the backbone's ``__init__``."""
        self.layers_to_capture = []
        self._dflash_capture_idx_map = {}

    def _decode_monokernel(self) -> bool:
        """Whether the decode layers run as monokernel launches.

        A launch runs the whole layer and hands over no intermediate state,
        so it has no tap; :meth:`AuxCaptureCausalLMMixin.require_aux_capture`
        refuses capture when this is true. Override in backbones with
        ``--decode-monokernel`` layers.
        """
        return False

    def capture_indices(self) -> set[int]:
        """The capture indices this backbone's forward produces a tap for.

        The layer indices form one contiguous range, which the refusal
        message in :class:`AuxCaptureCausalLMMixin` relies on.
        """
        num_layers = len(self.layers)
        indices = set(range(num_layers))
        if self.taps_final_norm_residual:
            indices.add(num_layers + 1)
        return indices

    def layer_taps(
        self, capture_idx: int, aux_hidden_states: list[torch.Tensor]
    ) -> list[torch.Tensor] | None:
        """The list capture point ``capture_idx`` appends its tap to, or
        ``None`` when no draft reads that point.

        Pass the result to the layer as its ``aux_hidden_states``, then to
        :meth:`hand_over_tap`.
        """
        return aux_hidden_states if capture_idx in self.layers_to_capture else None

    def hand_over_tap(
        self,
        capture_idx: int,
        taps: list[torch.Tensor] | None,
        ctx: ForwardContext,
    ) -> None:
        """Pass the tap capture point ``capture_idx`` just appended to the
        drafter's ``ctx.target_capture_sink``, if the forward has one.

        ``taps`` is what :meth:`layer_taps` returned for the same point;
        ``None`` (not a capture point) hands over nothing.
        """
        if taps is not None and ctx.target_capture_sink is not None:
            notify_target_capture(
                ctx.target_capture_sink,
                self._dflash_capture_idx_map,
                capture_idx,
                taps,
            )

    def aux_capture_output(
        self, aux_hidden_states: list[torch.Tensor]
    ) -> list[torch.Tensor] | None:
        """The forward's second return value: the taps when any were
        collected, otherwise ``None``.

        Keyed on the collected taps rather than ``layers_to_capture`` because
        an idle forward of ``BaseDecoderLayer`` appends no tap: it then
        returns ``None``, not an empty list. Layers that append a zero-row tap
        on an idle forward get the same result either way.
        """
        return aux_hidden_states if aux_hidden_states else None


class AuxCaptureCausalLMMixin:
    """Entry-class half of aux capture: opt in and install the taps.

    Put it before ``BaseCausalLM`` in the bases. ``self.model`` must be an
    :class:`AuxCaptureModelMixin` backbone. Checkpoint layer ids are
    validated here, so a draft cannot name a layer whose tap the forward
    would silently skip (and fail later with a tap-count mismatch far from
    the cause).
    """

    supports_aux_capture: ClassVar[bool] = True

    def require_aux_capture(self) -> None:
        """Refuse a capture request this model's forward cannot serve."""
        super().require_aux_capture()
        if self.model._decode_monokernel():
            raise NotImplementedError(
                f"{type(self).__name__} aux hidden-state capture (EAGLE3/DFLASH) "
                "does not support --decode-monokernel: a monokernel launch runs "
                "the whole layer and exposes no tap"
            )

    def set_eagle3_layers_to_capture(self, layer_ids: list[int] | None = None) -> None:
        """Install the taps an EAGLE3 draft reads.

        Args:
            layer_ids: The checkpoint's target layer ids, each tapped at
                capture index ``id + 1``. ``None`` taps the default capture
                indices ``[2, num_layers // 2, num_layers - 3]`` as given.
        """
        self.require_aux_capture()
        num_layers = len(self.model.layers)
        if layer_ids is None:
            capture_layers = [2, num_layers // 2, num_layers - 3]
        else:
            # Id -1 taps the embedding output (layer 0's input); id
            # num_layers taps the final norm's residual, if the backbone has it.
            self._refuse_untappable(
                layer_ids, "EAGLE3", first_id=-1, final_id=num_layers
            )
            capture_layers = [val + 1 for val in layer_ids]
        self.capture_aux_hidden_states = True
        self.model.layers_to_capture = capture_layers

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        """Install the taps a DFLASH/DSpark draft reads.

        Each target layer id ``i`` is tapped at capture index ``i + 1``. The
        last layer's output enters no layer; where the backbone
        ``taps_final_norm_residual`` it is tapped as ``num_layers + 1``,
        otherwise it cannot be named. The draft concatenates the taps in
        ascending capture order, which ``_dflash_capture_idx_map`` records
        for the sink hand-off.
        """
        self.require_aux_capture()
        if len(set(layer_ids)) != len(layer_ids):
            raise ValueError("DFLASH target_layer_ids must be unique.")
        num_layers = len(self.model.layers)
        # The last layer's id takes the final-norm tap, if the backbone has it.
        self._refuse_untappable(
            layer_ids, "DFLASH", first_id=0, final_id=num_layers - 1
        )
        capture_layers = [
            val + 1 if val + 1 < num_layers else num_layers + 1 for val in layer_ids
        ]
        capture_layers.sort()
        self.capture_aux_hidden_states = True
        self.model.layers_to_capture = capture_layers
        self.model._dflash_capture_idx_map = {
            layer_idx: i for i, layer_idx in enumerate(capture_layers)
        }

    def _refuse_untappable(
        self, layer_ids: list[int], algorithm: str, *, first_id: int, final_id: int
    ) -> None:
        """Raise for the target layer ids the forward produces no tap for.

        Id ``i`` from ``first_id`` to ``num_layers - 2`` is tapped at layer
        ``i + 1``'s input; ``final_id`` names the final norm's residual
        (capture index ``num_layers + 1``), valid only where the backbone
        taps it.
        """
        num_layers = len(self.model.layers)
        tappable = self.model.capture_indices()
        # Id i is tapped at capture index i + 1; ids from first_id up to
        # num_layers - 2 name a layer input.
        layer_tap_ids = sorted(
            c - 1 for c in tappable if first_id <= c - 1 <= num_layers - 2
        )
        has_final = num_layers + 1 in tappable
        invalid = [
            val
            for val in layer_ids
            if val not in layer_tap_ids and not (has_final and val == final_id)
        ]
        if not invalid:
            return
        valid = []
        if layer_tap_ids:
            first, last = layer_tap_ids[0], layer_tap_ids[-1]
            valid.append(str(first) if first == last else f"{first} to {last}")
        if has_final:
            valid.append(f"{final_id} (the final norm's residual)")
        raise ValueError(
            f"{algorithm} target layer ids {invalid} have no tap in this "
            f"{num_layers}-layer model: valid ids are {', and '.join(valid) or 'none'}."
        )
