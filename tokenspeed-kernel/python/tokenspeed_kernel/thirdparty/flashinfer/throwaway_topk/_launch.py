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

"""Reuse compiled prefill stages without retaining the first layer's activations."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class _View:
    slot: int
    shape: torch.Size
    stride: tuple[int, ...]
    dtype: torch.dtype

    def bind(self, inputs):
        value = inputs[self.slot]
        if value.dtype != self.dtype:
            value = value.view(self.dtype)
        if value.shape != self.shape or value.stride() != self.stride:
            value = value.as_strided(self.shape, self.stride)
        return value


class _Arguments:
    """Keep fixed stage scratch and rebind only views of live tensor arguments."""

    def __init__(self, args, slots):
        self.fixed = list(args)
        self.views = []
        self.nested = []
        for i, arg in enumerate(args):
            if isinstance(arg, tuple):
                self.nested.append((i, _Arguments(arg, slots)))
            elif isinstance(arg, torch.Tensor) and arg.data_ptr() in slots:
                self.views.append(
                    (
                        i,
                        _View(
                            slots[arg.data_ptr()], arg.shape, arg.stride(), arg.dtype
                        ),
                    )
                )
            else:
                continue
            self.fixed[i] = None

    def bound_slots(self):
        for _, view in self.views:
            yield view.slot
        for _, child in self.nested:
            yield from child.bound_slots()

    def bind(self, inputs):
        args = self.fixed.copy()
        for i, view in self.views:
            args[i] = view.bind(inputs)
        for i, child in self.nested:
            args[i] = child.bind(inputs)
        return tuple(args)


class _Stage:
    def __init__(self, stage, slots):
        self.launch = stage.compiled_fn
        self.args = _Arguments(stage.arguments.args, slots)
        self.kwargs = stage.arguments.kwargs

    def run(self, inputs):
        self.launch(*self.args.bind(inputs), **self.kwargs)


class PrefillPlan:
    """Retain the four compiled stages and scratch for one tile geometry.

    Each launch supplies the current layer's Q, optional scales, weights,
    causal bounds and output. Gathered K and its scales stay at fixed addresses.
    """

    def __init__(self, prepared, inputs):
        slots = {v.data_ptr(): i for i, v in enumerate(inputs) if v is not None}
        self.stages = [(name, _Stage(stage, slots)) for name, stage in prepared.stages]
        # Preparation must not substitute padded copies that would pin the first layer's data.
        bound = {slot for _, stage in self.stages for slot in stage.args.bound_slots()}
        names = ("query", "query scales", "weights", "starts", "ends", "output")
        for i, (name, tensor) in enumerate(zip(names, inputs, strict=True)):
            if tensor is not None and i not in bound:
                raise ValueError(f"Prefill plan did not bind the live {name} tensor")
        self.resolved_backend = prepared.resolved_backend
        self._candidate_arena = prepared._candidate_arena
        self.recovery_queue = prepared.recovery_queue
        self.recovery_qtile = prepared.recovery_qtile
        self.candidates = prepared.candidates
        self.counts = prepared.counts

    def run(self, inputs):
        """Launch the recorded stages in order and write directly to the supplied output."""
        for _, stage in self.stages:
            stage.run(inputs)
