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
    row_axis: int

    def bind(self, inputs):
        value = inputs[self.slot]
        if value.dtype != self.dtype:
            value = value.view(self.dtype)
        if value.stride() == self.stride:
            return value
        if value.numel() == self.shape.numel():
            return value.as_strided(self.shape, self.stride)
        shape = list(self.shape)
        shape[self.row_axis] = value.numel() // self.stride[self.row_axis]
        return value.as_strided(shape, self.stride)


class _Arguments:
    """Keep fixed stage scratch and rebind only views of live tensor arguments."""

    def __init__(self, args, slots, mxfp4):
        self.fixed = list(args)
        self.views = []
        self.nested = []
        for i, arg in enumerate(args):
            if isinstance(arg, tuple):
                self.nested.append((i, _Arguments(arg, slots, mxfp4)))
            elif isinstance(arg, torch.Tensor) and arg.data_ptr() in slots:
                slot = slots[arg.data_ptr()]
                # MXFP4 packs query heads into MMA groups on the last axis.
                axis = -1 if mxfp4 and slot < 3 else 0
                self.views.append(
                    (i, _View(slot, arg.shape, arg.stride(), arg.dtype, axis))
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
        return args


class _Stage:
    def __init__(self, name, stage, slots, prepared):
        self.launch = stage.compiled_fn
        args = stage.arguments.args
        mxfp4 = prepared.qkv_dtype == "mxfp4"
        self.args = _Arguments(args, slots, mxfp4)
        self.kwargs = stage.arguments.kwargs
        self.name = name
        self.capacity = len(prepared.output)
        self.banked = prepared._prims_banked_candidates
        self.query_tile = prepared._candidate_config.tile_q if self.banked else 1
        # PrimsTS can append sampler scratch after the two scalar arguments.
        self.sampler_rows_arg = 13 if mxfp4 else 12

    def run(self, inputs, *, live_rows):
        args = self.args.bind(inputs)
        if self.name == "K4" and self.banked:
            # The FP8 PrimsTS recovery launch wraps the GEMM arguments and CTA count.
            args[0][-2] = live_rows
            args[0] = tuple(args[0])
        elif live_rows == self.capacity:
            self.launch(*args, **self.kwargs)
            return
        elif self.name == "K1":
            args[self.sampler_rows_arg] = live_rows
        elif self.name == "K2":
            if self.banked:
                # FP8 PrimsTS takes a group count, not a token count.
                args[-4] = (live_rows + self.query_tile - 1) // self.query_tile
            else:
                args[-2] = live_rows
        elif self.name == "K4":
            args[-2] = live_rows
        self.launch(*args, **self.kwargs)


class PrefillPlan:
    """Retain the compiled stages and scratch for one tile geometry.

    Each launch supplies the current layer's Q, optional scales, weights,
    causal bounds and output. Gathered K and its scales stay at fixed addresses.
    """

    def __init__(self, prepared, inputs):
        slots = {v.data_ptr(): i for i, v in enumerate(inputs) if v is not None}
        self.capacity = len(inputs[0])
        self.topk = inputs[-1].shape[1]
        self.mxfp4 = prepared.qkv_dtype == "mxfp4"
        self.stages = [
            (name, _Stage(name, stage, slots, prepared))
            for name, stage in prepared.stages
        ]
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

    def bind_inputs(self, inputs, *, live_rows: int):
        """Validate the aligned inputs and limit the selector grid to the live output."""
        q, scales, weights, starts, ends, out = inputs
        rows = len(q)
        if not 0 < live_rows <= rows <= self.capacity or rows % 8:
            raise ValueError(
                "Live queries must fit the eight-row-aligned input tile and prepared capacity"
            )
        if (scales is not None) != self.mxfp4 or (
            scales is not None and len(scales) != rows
        ):
            raise ValueError(
                "Query scales must match the prepared format and tile rows"
            )
        if not len(weights) == len(starts) == len(ends) == rows:
            raise ValueError("Weights and bounds must cover the aligned query tile")
        if out.ndim != 2 or out.shape[1] != self.topk or len(out) < live_rows:
            raise ValueError("Output must have top-k columns and cover all live rows")
        return inputs if len(out) == live_rows else (*inputs[:-1], out[:live_rows])

    def run(self, inputs, *, live_rows: int):
        """Score the valid query rows of an MMA-aligned tile."""
        self.run_tile(inputs, live_rows=live_rows, first_tile=True)

    def run_tile(self, inputs, *, live_rows: int, first_tile: bool):
        """Reuse transposed K scales across tiles of the same gathered keys."""
        inputs = self.bind_inputs(inputs, live_rows=live_rows)
        for name, stage in self.stages:
            # Compact K also updates per-query thresholds in its scales stage.
            if (
                not first_tile
                and name == "scales"
                and stage.launch is torch.Tensor.copy_
            ):
                continue
            stage.run(inputs, live_rows=live_rows)
