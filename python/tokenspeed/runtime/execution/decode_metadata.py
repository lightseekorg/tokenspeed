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

"""Opt-in graph decode preparation for drafters sharing the target's buffers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from tokenspeed.runtime.execution.drafter.base import BaseDrafter

if TYPE_CHECKING:
    from tokenspeed.runtime.engine.scheduler_utils import BlockTablePrefix


def decode_planner(drafter, backend, grammar_inputs, lengths, width):
    """Ask only for uniform, unconstrained decode. A paused matcher still counts."""
    plan = drafter.plan_decode_metadata if isinstance(drafter, BaseDrafter) else None
    if (
        plan is None
        or backend not in (None, "none", "xgrammar")
        or (
            grammar_inputs is not None
            and any(g is not None for g in grammar_inputs.grammars)
        )
        or len(lengths) == 0
        or width <= 0
        or any(n != width for n in lengths)
    ):
        return None
    return plan


@dataclass(frozen=True, slots=True)
class DecodeMetadataPlan:
    """Two phases keep the ordinary path usable until every destination is known.

    An optional drafter planner supplies row vectors to pack with the cache
    tables. Binding the resulting views must not touch replay buffers. Return
    None to decline, or a callable that fills inputs, padded rows, history,
    backend metadata, source counts, fresh execution slots (via
    ``InputBuffers.fused_fresh_slots``; the executor clears any prior view
    before calling ``prepare``), and optional NaN flags on this stream.
    Once the callable starts, errors propagate to avoid replaying partial writes.

    When ``finish`` is supplied, the executor invokes it once after replay on
    un-overlapped pure decode batches to advance the cache frontier and pack
    clamped tokens, lengths, ends, and optional NaN flags into a single async
    D2H copy. Returning None before mutating state falls back cleanly to the
    ordinary update and D2H path.
    """

    prefix: BlockTablePrefix
    decode_ids: list[int] | None
    bind: Callable[
        [Mapping[str, torch.Tensor]], Callable[[torch.Tensor | None], None] | None
    ]
    finish: (
        Callable[
            [
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor | None,
            ],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None,
        ]
        | None
    ) = None

    def prepare(self, tables, *, join, nan_guard, bs: int) -> bool:
        # Compact table uploads keep their own representation and skip the prefix.
        launch = self.bind(tables) if self.prefix.views else None
        if launch is None:
            # Reuse staged draws on compact uploads and late refusals. Calling
            # the sampler a second time would advance its per-slot generators.
            for host, dst in self.prefix.copies:
                dst.copy_(host, non_blocking=True)
            return False
        join()
        launch(nan_guard.begin_fused_reset(bs))
        return True
