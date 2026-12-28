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

"""The per-rank dimensions of a GLM-5.3-Flash layer that its FFN launch
serves.

A plan carries its :class:`Dims` (``Plan.dims``) and the stages read them at
compile time (``schedule.dims(plan)``). The model's own constants (4
hyper-connection streams, 24 mixes, top 8 of 288 routed experts and one
shared expert) stay constants of the stage modules; the packing checks them
on the weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

HC = 4  # hyper-connection streams
MIXES = (2 + HC) * HC  # pre, post and comb logits of one sublayer: 24
EXPERTS = 288  # routed experts
TOP_K = 8  # routed experts a row
# Picks a row: its TOP_K routes, then the shared expert (the regular A4W4
# launch runs it as expert EXPERTS, one more route every row takes).
PICKS = TOP_K + 1
ROUTED_SCALE = 2.5  # routed_scaling_factor
SWIGLU_LIMIT = 10.0


@dataclass(frozen=True)
class Dims:
    """One rank's dimensions of a GLM-5.3-Flash layer (attention TP = MoE TP
    = dense TP = ``world``, MoE EP 1).

    Args:
        hidden: Model width; every rank holds whole rows of the streams.
        inter: Intermediate width of an expert (routed and shared) a rank
            holds. A dense layer's launch carries it too: it sizes the
            mailbox layout that every launch shares.
        world: Ranks of the tensor-parallel group.
        dsa: None, or the next layer's DSA attention front that the
            launch's tail runs (``dsa.DsaDims``).
        dense: None for a MoE layer's launch, or the dense MLP that a dense
            layer's launch runs in place of the router and the experts
            (``dense.DenseDims``).
    """

    hidden: int
    inter: int
    world: int
    dsa: Any = None
    dense: Any = None

    def __post_init__(self) -> None:
        if self.hidden % 512 or self.inter % 128 or self.world not in (2, 4):
            raise ValueError(f"unsupported GLM-5.3-Flash dimensions {self}")


# GLM-5.3-Flash at TP4: hidden 4096, expert width 2048 / 4.
FLASH_TP4 = Dims(hidden=4096, inter=512, world=4)

__all__ = [
    "EXPERTS",
    "FLASH_TP4",
    "HC",
    "MIXES",
    "PICKS",
    "ROUTED_SCALE",
    "SWIGLU_LIMIT",
    "TOP_K",
    "Dims",
]
