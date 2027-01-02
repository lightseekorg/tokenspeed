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

"""The per-rank dimensions of a DeepSeek V4.1 Flash layer that its
monokernels serve.

A plan carries its :class:`Dims` (``Plan.dims``), and the stages read them
from the plan at compile time (``schedule.dims(plan)``), so each TP size
compiles its own launches from one source. The fields are the ones that
differ between the served tensor-parallel splits; the model's own constants
(4 hyper-connection streams, 24 mixes, top 6 of 384 routed experts) stay
constants of the stage modules, and the packing checks them on the weights.
"""

from __future__ import annotations

from dataclasses import dataclass

HC = 4  # hyper-connection streams
MIXES = (2 + HC) * HC  # pre, post and comb logits of one sublayer: 24
EXPERTS = 384  # routed experts
TOP_K = 6  # routes a row
ROUTED_SCALE = 1.5  # routed_scaling_factor
SWIGLU_LIMIT = 10.0


@dataclass(frozen=True)
class Dims:
    """One rank's dimensions of a DeepSeek V4.1 Flash decoder layer
    (attention TP = MoE TP = ``world``, MoE EP 1).

    Args:
        hidden: Model width; every rank holds whole rows of the residual.
        inter: Intermediate width of an expert (routed and shared) a rank holds.
        world: Ranks of the tensor-parallel group.
        experts: Routed experts (the DSpark draft's 128).
        top_k: Routes a row (the DSpark draft's 3).
    """

    hidden: int
    inter: int
    world: int
    experts: int = EXPERTS
    top_k: int = TOP_K

    def __post_init__(self) -> None:
        if self.hidden % 512 or self.inter % 32 or self.world not in (1, 2, 4, 8):
            raise ValueError(f"unsupported DeepSeek V4.1 dimensions {self}")

    @property
    def groups(self) -> int:
        """32-value groups of a hidden row (MXFP4 / MXFP8 scale groups)."""
        return self.hidden // 32


# V4.1 Flash at TP4: hidden 5120, expert width 2304 / 4.
FLASH_TP4 = Dims(hidden=5120, inter=576, world=4)

__all__ = [
    "EXPERTS",
    "FLASH_TP4",
    "HC",
    "MIXES",
    "ROUTED_SCALE",
    "SWIGLU_LIMIT",
    "TOP_K",
    "Dims",
]
